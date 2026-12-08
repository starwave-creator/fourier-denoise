"""Prepare real low-light pairs from SID (Sony a7S II) for the fourier-denoise study.

What it does, in order:
  1. Reads the file list of the public Sony zip through HTTP range requests
     (it never downloads the whole 27 GB).
  2. Picks pairs with a fixed rule: only scenes of the official TEST list, the same
     number of scenes for each exposure ratio (x100, x250, x300), no scene twice,
     chosen with a fixed random seed.
  3. Downloads just those files, decodes each one with rawpy and keeps the RAW values
     (no demosaicing, no white balance, no gamma) split in the four Bayer planes.
  4. Saves crops of the same place from the short and the long exposure
     (crops with the most contrast and without saturation, same rule for all).
  5. Writes manifest.json (what was picked, SHA-256 of every source file, black and
     white levels) so anyone can rebuild the same crops from the original zip.

Setup (once):   py -m pip install rawpy numpy remotezip
Run:            py sid_prepare.py
Options:        --out DIR        output folder (default: sid_prepared)
                --per-ratio N    scenes per exposure ratio (default: 4, so 12 pairs)
                --crops N        crops per pair (default: 4)
                --size N         crop side in sensor pixels, even (default: 512)
                --seed N         selection seed (default: 20261208)
                --delete-arw     delete each downloaded .ARW after decoding it
                --url URL        zip address (default: the public Sony2025.zip)

Dataset: Chen, Chen, Xu and Koltun, "Learning to See in the Dark", CVPR 2018.
MIT License according to the project page. If you use it, cite the paper.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_URL = "https://storage.googleapis.com/isl-datasets/SID/Sony2025.zip"
RATIOS = (100, 250, 300)
PLANE_NAMES = ("R", "G1", "B", "G2")  # libraw colour indexes 0, 1, 2, 3
NAME_RE = re.compile(r"(\d{5})_(\d{2})_([0-9.]+)s\.ARW$", re.IGNORECASE)
# Scenes the SID authors flag as misaligned with their reference (README update, Aug 2018).
# They must not be used for quantitative results.
MISALIGNED = {"10034", "10045", "10172"}
CITATION = (
    'Chen Chen, Qifeng Chen, Jia Xu and Vladlen Koltun, "Learning to See in the Dark", '
    "CVPR 2018 (MIT License according to the project page)."
)


def scene_of(name):
    return Path(name).name.split("_")[0]


def exposure_of(name):
    match = NAME_RE.search(name)
    return float(match.group(3)) if match else None


def parse_list(test_list_text):
    """Map short-exposure file name -> {"iso", "f_number", "list_line"} from the official list."""
    info = {}
    for line in (test_list_text or "").splitlines():
        parts = line.split()
        if not parts:
            continue
        rest = " ".join(parts[2:])
        iso = re.search(r"ISO\s*(\d+)", rest, re.IGNORECASE)
        fnum = re.search(r"\bF\s*([0-9.]+)", rest, re.IGNORECASE)
        info[Path(parts[0]).name] = {
            "iso": int(iso.group(1)) if iso else None,
            "f_number": float(fnum.group(1)) if fnum else None,
            "list_line": line.strip(),
        }
    return info


def build_pairs(names, test_list_text=None):
    """Return {ratio: [(short_name, long_name), ...]} using only the test split if given."""
    arw = [n for n in names if n.lower().endswith(".arw")]
    shorts = [n for n in arw if "/short/" in n.lower()]
    longs = {scene_of(n): n for n in arw if "/long/" in n.lower()}
    if test_list_text:
        allowed = {Path(line.split()[0]).name for line in test_list_text.splitlines() if line.split()}
        shorts = [n for n in shorts if Path(n).name in allowed]
    pairs = {ratio: [] for ratio in RATIOS}
    for short in sorted(shorts):
        long_ = longs.get(scene_of(short))
        if long_ is None:
            continue
        e_short, e_long = exposure_of(short), exposure_of(long_)
        if not e_short or not e_long:
            continue
        measured = e_long / e_short
        ratio = min(RATIOS, key=lambda r: abs(r - measured))
        if abs(ratio - measured) <= 5:
            pairs[ratio].append((short, long_))
    return pairs


def pick_pairs(pairs, per_ratio, seed):
    """Fixed rule: per ratio, shuffle the scenes with the seed and keep the first ones."""
    rng = random.Random(seed)
    used, chosen = set(), []
    for ratio in RATIOS:
        by_scene = {}
        for short, long_ in pairs[ratio]:
            by_scene.setdefault(scene_of(short), []).append((short, long_))
        scenes = sorted(s for s in by_scene if s not in used)
        rng.shuffle(scenes)
        taken = 0
        for scene in scenes:
            if taken == per_ratio:
                break
            if scene in MISALIGNED:
                continue  # skipped here so the shuffle (and every other pick) stays the same
            short, long_ = rng.choice(sorted(by_scene[scene]))
            used.add(scene)
            chosen.append((ratio, short, long_))
            taken += 1
    return chosen


def pack_planes(bayer, colors):
    """Split a Bayer mosaic into 4 planes ordered by libraw colour index (R, G1, B, G2)."""
    h, w = (bayer.shape[0] // 2) * 2, (bayer.shape[1] // 2) * 2
    planes = [None] * 4
    for i in (0, 1):
        for j in (0, 1):
            planes[int(colors[i, j])] = bayer[i:h:2, j:w:2]
    if any(p is None for p in planes):
        raise ValueError("Unexpected colour pattern (need 4 distinct colour indexes).")
    return np.stack(planes)


def choose_crops(long_planes, black, white, count, half, rng, tries=80):
    """Crops with the most contrast in the long exposure, without saturation, no overlap."""
    _, height, width = long_planes.shape
    signal = (long_planes.astype(np.float32) - black[:, None, None]).mean(axis=0)
    candidates = []
    for _ in range(tries):
        y = rng.randrange(0, height - half + 1)
        x = rng.randrange(0, width - half + 1)
        patch = long_planes[:, y:y + half, x:x + half]
        if (patch >= 0.98 * white).mean() > 0.001:
            continue
        candidates.append((float(signal[y:y + half, x:x + half].std()), y, x))
    candidates.sort(reverse=True)
    chosen = []
    for score, y, x in candidates:
        if all(abs(y - cy) >= half or abs(x - cx) >= half for _, cy, cx in chosen):
            chosen.append((score, y, x))
        if len(chosen) == count:
            break
    return chosen


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decode(path):
    """Decode one ARW: RAW values in 4 planes (uint16), black levels, white level."""
    import rawpy  # imported here so the selection logic can be tested without it

    with rawpy.imread(str(path)) as raw:
        bayer = raw.raw_image_visible.copy()
        colors = raw.raw_colors_visible.copy()
        black = np.array(raw.black_level_per_channel, dtype=np.float32)
        white = float(raw.white_level)
    planes = pack_planes(bayer, colors).astype(np.uint16)
    return planes, black, white


def fetch(archive, name, folder):
    """Extract one file from the remote zip unless it is already there."""
    info = archive.getinfo(name)
    target = folder / name
    if target.exists() and target.stat().st_size == info.file_size:
        return target
    archive.extract(name, path=str(folder))
    return target


def run(args):
    from remotezip import RemoteZip

    out = Path(args.out)
    arw_dir, crop_dir = out / "arw", out / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    arw_dir.mkdir(parents=True, exist_ok=True)
    half = args.size // 2

    print("1. Reading the zip's file list...")
    archive = RemoteZip(args.url)
    names = archive.namelist()
    list_name = next((n for n in names if n.endswith("Sony_test_list.txt")), None)
    test_text = archive.read(list_name).decode("utf-8", "replace") if list_name else None
    print(f"   {len(names)} entries; official test list: {'found' if list_name else 'NOT found (using all scenes)'}")
    list_info = parse_list(test_text)
    with_iso = sum(1 for v in list_info.values() if v["iso"])
    print(f"   list rows: {len(list_info)}, rows with ISO: {with_iso}")
    if list_info and not with_iso:
        print("   WARNING: no ISO found in the list. First row: " + next(iter(list_info.values()))["list_line"])
    pairs = build_pairs(names, test_text)
    for ratio in RATIOS:
        print(f"   ratio x{ratio}: {len(pairs[ratio])} candidate pairs")
    chosen = pick_pairs(pairs, args.per_ratio, args.seed)
    print(f"2. Picked {len(chosen)} pairs (seed {args.seed}); misaligned scenes excluded: {sorted(MISALIGNED)}.")
    previous = out / "manifest.json"
    if previous.exists():
        try:
            old = json.loads(previous.read_text(encoding="utf-8"))
            old_pairs = sorted({(c["scene"], c["short_source"]) for c in old.get("crops", [])})
            new_pairs = sorted((scene_of(sh), sh) for _, sh, _ in chosen)
            print("   same 12 pairs as the previous manifest: " + ("YES" if old_pairs == new_pairs else "NO (check before using)"))
        except Exception as error:
            print(f"   could not compare with the previous manifest: {error}")
    if not chosen:
        print("   Nothing to do. Send me this output.")
        return 4

    entries = []
    for number, (ratio, short, long_) in enumerate(chosen, 1):
        scene = scene_of(short)
        meta = list_info.get(Path(short).name, {})
        print(f"3.{number:02d} scene {scene}, ratio x{ratio}, ISO {meta.get('iso')}, F{meta.get('f_number')}")
        started = time.time()
        short_path = fetch(archive, short, arw_dir)
        long_path = fetch(archive, long_, arw_dir)
        short_sha, long_sha = sha256(short_path), sha256(long_path)
        short_planes, black, white = decode(short_path)
        long_planes, black_long, white_long = decode(long_path)
        if short_planes.shape != long_planes.shape:
            print("     skipped: the two images have different sizes")
            continue
        rng = random.Random(f"{args.seed}-{scene}")
        crops = choose_crops(long_planes, black_long, white_long, args.crops, half, rng)
        for k, (score, y, x) in enumerate(crops, 1):
            stack = np.stack([short_planes[:, y:y + half, x:x + half],
                              long_planes[:, y:y + half, x:x + half]])  # (2, 4, half, half)
            file_name = f"{scene}_x{ratio}_{k}.bin"
            stack.astype("<u2").tofile(crop_dir / file_name)
            entries.append({
                "file": f"crops/{file_name}", "scene": scene, "ratio": ratio,
                "short_source": short, "long_source": long_,
                "short_exposure_s": exposure_of(short), "long_exposure_s": exposure_of(long_),
                "iso": meta.get("iso"), "f_number": meta.get("f_number"),
                "list_line": meta.get("list_line"),
                "crop_plane_y": y, "crop_plane_x": x, "contrast_score": round(score, 3),
                "shape": [2, 4, half, half], "dtype": "uint16 little-endian",
                "order": "[0]=short exposure (noisy), [1]=long exposure (reference); then planes " + "/".join(PLANE_NAMES),
                "black_levels_short": [float(b) for b in black],
                "black_levels_long": [float(b) for b in black_long],
                "white_level": white,
                "short_sha256": short_sha, "long_sha256": long_sha,
            })
        print(f"     {len(crops)} crops in {time.time() - started:.0f} s")
        if args.delete_arw:
            short_path.unlink()
            long_path.unlink()

    archive.close()
    manifest = {
        "dataset": "SID (See-in-the-Dark), Sony a7S II subset",
        "citation": CITATION,
        "source_zip": args.url,
        "selection": {"seed": args.seed, "per_ratio": args.per_ratio, "crops_per_pair": args.crops,
                      "crop_side_sensor_pixels": args.size, "split": "official test list" if test_text else "all",
                      "excluded_misaligned_scenes": sorted(MISALIGNED)},
        "planes_order": list(PLANE_NAMES),
        "crops": entries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    size_mb = sum(p.stat().st_size for p in crop_dir.glob("*.bin")) / 1e6
    print(f"\nDONE: {len(entries)} crops ({size_mb:.0f} MB) in {crop_dir.resolve()}")
    print(f"Manifest: {(out / 'manifest.json').resolve()}")
    return 0


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out", default="sid_prepared")
    parser.add_argument("--per-ratio", type=int, default=4)
    parser.add_argument("--crops", type=int, default=4)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--delete-arw", action="store_true")
    args = parser.parse_args()
    if args.size % 2:
        parser.error("--size must be even")
    for module in ("rawpy", "remotezip"):
        try:
            __import__(module)
        except ImportError:
            print(f"{module} is missing. Install with: py -m pip install rawpy numpy remotezip")
            return 1
    return run(args)


if __name__ == "__main__":
    log = open("sid_prepare_log.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    code = 1
    try:
        code = main()
    except Exception:
        import traceback

        traceback.print_exc(file=sys.stdout)
    print(f"\nExit code {code}. Everything above is also saved in sid_prepare_log.txt")
    sys.stdout = sys.__stdout__
    log.close()
    try:
        input("Press Enter to close this window...")
    except EOFError:
        pass
    sys.exit(code)
