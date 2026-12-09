"""Rebuild the SID crops of the study from a local copy of the dataset, or show how they were chosen.

Two modes.

1. Rebuild (the step needed to reproduce the study):

       python tools/sid_prepare.py --sid DIR [--out data/sid-crops]

   DIR is a local copy of the Sony subset of SID (the folder that holds
   Sony/short/ and Sony/long/, or the Sony folder itself). The script reads
   data/sid-crops/manifest.json, checks the SHA-256 of every source ARW file
   against the manifest, decodes it with rawpy (raw values, no demosaicing, no
   white balance), splits the four Bayer planes in the order R, G1, B, G2 and
   cuts each crop at the position recorded in the manifest. The crops are
   written to <out>/crops/ and their SHA-256 is compared with the values
   published in results/data_check.json. The manifest is never written. The
   exit code is 0 only if every source file and every crop matches.
   This mode has not been run end to end with the published package (it needs
   the 25 GB dataset); the crops of the study were cut by the selection code
   below, from the same files, with the same decoding and plane order.

2. How the crops were chosen (documentation; not needed to reproduce):

       python tools/sid_prepare.py --select-from ZIP_OR_URL --out FOLDER

   This is the code that made the selection on 2026-12-08, before the
   protocol. It reads the file list of the Sony zip (a local zip file, or the
   authors' zip through HTTP range requests with the optional remotezip
   package), keeps the scenes of the official test list, drops the scenes the
   authors flag as misaligned (10034, 10045, 10172), picks 4 scenes per
   exposure ratio (x100, x250, x300) with seed 20261208, and in each scene draws
   80 windows of 512 x 512 sensor pixels at random (seed "20261208-<scene>"),
   drops windows with more than 0.1 % of pixels at or above 98 % of the white
   level in the long exposure, and keeps the 4 non-overlapping windows with the
   largest standard deviation of the long exposure (mean of the four planes,
   black level subtracted). It writes the crops and a new manifest in FOLDER,
   never in data/sid-crops. The study used the authors' zip
   (https://storage.googleapis.com/isl-datasets/SID/Sony2025.zip). Since
   September 2025 the authors ask users to download the data manually and keep
   a local copy instead of downloading it again for every run, so prefer a
   local copy of the zip.

Requirements: numpy and rawpy (requirements-optional.txt); remotezip only for
--select-from with a URL.

Dataset: Chen, Chen, Xu and Koltun, "Learning to See in the Dark", CVPR 2018.
The project page states no license for the data; the README of the authors'
repository asks: "If you use our code and dataset for research, please cite
our paper". See DATA.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "sid-crops"
MANIFEST = DEFAULT_OUT / "manifest.json"
PUBLISHED_CHECK = ROOT / "results" / "data_check.json"
RATIOS = (100, 250, 300)
PLANE_NAMES = ("R", "G1", "B", "G2")  # libraw colour indexes 0, 1, 2, 3
NAME_RE = re.compile(r"(\d{5})_(\d{2})_([0-9.]+)s\.ARW$", re.IGNORECASE)
# Scenes the SID authors flag as misaligned with their reference (README update, Aug 2018).
# They must not be used for quantitative results.
MISALIGNED = {"10034", "10045", "10172"}
CITATION = ('Chen Chen, Qifeng Chen, Jia Xu and Vladlen Koltun, "Learning to See in the Dark", CVPR 2018. '
            "The project page states no license for the data; the authors ask that their paper be cited (see DATA.md).")


# ---------------------------------------------------------------------------- shared helpers
def scene_of(name):
    return Path(name).name.split("_")[0]


def exposure_of(name):
    match = NAME_RE.search(name)
    return float(match.group(3)) if match else None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


def crop_id(entry):
    return Path(entry["file"]).stem


# ---------------------------------------------------------------------------- mode 1: rebuild from a local copy
def find_raw(sid_dir: Path, rel: str) -> Path | None:
    """The ARW file named in the manifest (for example Sony/short/x.ARW) inside a local copy of SID."""
    parts = Path(rel).parts
    for candidate in (sid_dir / rel, sid_dir / Path(*parts[1:]), sid_dir / "Sony" / Path(*parts[1:])):
        if candidate.is_file():
            return candidate
    return None


def published_crop_hashes() -> dict:
    if not PUBLISHED_CHECK.is_file():
        return {}
    with open(PUBLISHED_CHECK, encoding="utf-8") as fh:
        return {c["crop"]: c["sha256"] for c in json.load(fh).get("crops", [])}


def rebuild(sid_dir: Path, out: Path) -> int:
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)
    expected = published_crop_hashes()
    if not expected:
        print("results/data_check.json not found: the crops are written but not compared with published hashes.")
    problems = []
    decoded = {}
    for entry in manifest["crops"]:
        cid = crop_id(entry)
        planes = {}
        for kind in ("short", "long"):
            rel = entry[f"{kind}_source"]
            if rel not in decoded:
                path = find_raw(sid_dir, rel)
                if path is None:
                    decoded[rel] = None
                    problems.append(f"{rel}: not found under {sid_dir}")
                else:
                    digest = sha256(path)
                    if digest != entry[f"{kind}_sha256"]:
                        problems.append(f"{rel}: SHA-256 {digest} differs from the manifest")
                    decoded[rel] = decode(path)
            if decoded[rel] is None:
                break
            p, black, white = decoded[rel]
            if [float(b) for b in black] != [float(b) for b in entry[f"black_levels_{kind}"]] or white != float(entry["white_level"]):
                problems.append(f"{cid}: black or white level of {rel} differs from the manifest")
            planes[kind] = p
        if len(planes) < 2:
            continue
        side = int(entry["shape"][-1])
        y, x = int(entry["crop_plane_y"]), int(entry["crop_plane_x"])
        stack = np.stack([planes["short"][:, y:y + side, x:x + side], planes["long"][:, y:y + side, x:x + side]])
        if stack.shape != tuple(entry["shape"]):
            problems.append(f"{cid}: shape {stack.shape}, expected {tuple(entry['shape'])}")
            continue
        target = out / entry["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        stack.astype("<u2").tofile(target)
        digest = sha256(target)
        status = "written"
        if cid in expected:
            status = "matches the published hash" if digest == expected[cid] else "DIFFERS from the published hash"
            if digest != expected[cid]:
                problems.append(f"{cid}: crop SHA-256 differs from results/data_check.json")
        print(f"{cid}: {status}")
    print(f"{len(manifest['crops'])} crops in the manifest; {len(problems)} problems.")
    for line in problems:
        print("  " + line)
    return 1 if problems else 0


# ---------------------------------------------------------------------------- mode 2: how the crops were chosen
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


def open_zip(source: str):
    if os.path.isfile(source):
        return zipfile.ZipFile(source)
    from remotezip import RemoteZip  # optional; only for a URL

    return RemoteZip(source)


def fetch(archive, name, folder):
    """Extract one file from the zip unless it is already there."""
    info = archive.getinfo(name)
    target = folder / name
    if target.exists() and target.stat().st_size == info.file_size:
        return target
    archive.extract(name, path=str(folder))
    return target


def select(source: str, out: Path, per_ratio: int, n_crops: int, size: int, seed: int) -> int:
    if out.resolve() == DEFAULT_OUT.resolve():
        print("--out must not be data/sid-crops: this mode writes a new manifest and must not replace the published one.")
        return 2
    arw_dir, crop_dir = out / "arw", out / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    arw_dir.mkdir(parents=True, exist_ok=True)
    half = size // 2
    archive = open_zip(source)
    names = archive.namelist()
    list_name = next((n for n in names if n.endswith("Sony_test_list.txt")), None)
    test_text = archive.read(list_name).decode("utf-8", "replace") if list_name else None
    list_info = parse_list(test_text)
    pairs = build_pairs(names, test_text)
    chosen = pick_pairs(pairs, per_ratio, seed)
    print(f"{len(names)} entries in the zip; official test list {'found' if list_name else 'not found'}; {len(chosen)} pairs picked (seed {seed}).")
    entries = []
    for ratio, short, long_ in chosen:
        scene = scene_of(short)
        meta = list_info.get(Path(short).name, {})
        started = time.time()
        short_path = fetch(archive, short, arw_dir)
        long_path = fetch(archive, long_, arw_dir)
        short_planes, black, white = decode(short_path)
        long_planes, black_long, white_long = decode(long_path)
        if short_planes.shape != long_planes.shape:
            print(f"scene {scene}: skipped, the two images have different sizes")
            continue
        rng = random.Random(f"{seed}-{scene}")
        for k, (score, y, x) in enumerate(choose_crops(long_planes, black_long, white_long, n_crops, half, rng), 1):
            stack = np.stack([short_planes[:, y:y + half, x:x + half], long_planes[:, y:y + half, x:x + half]])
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
                "short_sha256": sha256(short_path), "long_sha256": sha256(long_path),
            })
        print(f"scene {scene} (x{ratio}): crops written in {time.time() - started:.0f} s")
    archive.close()
    manifest = {
        "dataset": "SID (See-in-the-Dark), Sony a7S II subset",
        "citation": CITATION,
        "source_zip": source,
        "selection": {"seed": seed, "per_ratio": per_ratio, "crops_per_pair": n_crops,
                      "crop_side_sensor_pixels": size, "split": "official test list" if test_text else "all",
                      "excluded_misaligned_scenes": sorted(MISALIGNED)},
        "planes_order": list(PLANE_NAMES),
        "crops": entries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(entries)} crops and manifest.json written in {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sid", help="local copy of the Sony subset of SID: rebuild the crops listed in data/sid-crops/manifest.json")
    mode.add_argument("--select-from", help="local zip file or URL of the Sony zip: repeat the selection (documentation only)")
    parser.add_argument("--out", help="output folder (rebuild: default data/sid-crops; selection: required, not data/sid-crops)")
    parser.add_argument("--per-ratio", type=int, default=4)
    parser.add_argument("--crops", type=int, default=4)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    try:
        import rawpy  # noqa: F401
    except ImportError:
        print("rawpy is missing: python -m pip install -r requirements-optional.txt")
        return 1
    if args.sid:
        return rebuild(Path(args.sid), Path(args.out) if args.out else DEFAULT_OUT)
    if not args.out:
        parser.error("--select-from needs --out")
    if args.size % 2:
        parser.error("--size must be even")
    return select(args.select_from, Path(args.out), args.per_ratio, args.crops, args.size, args.seed)


if __name__ == "__main__":
    sys.exit(main())
