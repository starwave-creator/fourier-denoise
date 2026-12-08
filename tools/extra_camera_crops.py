"""Cut the second-camera crops (real sensor noise, no reference) from the raw frames.

Six 512 x 512 sensor-pixel windows of night photos taken with a Sony ILCE-7RM5
(alpha 7R V) at ISO 10000 were approved for publication: they show no people,
plates, phone numbers, readable text or logos. The full frames are private and
are not part of the package; each source frame is identified here only by the
SHA-256 of its raw file, so that no file name is published.

For each crop: read the raw file with rawpy, take the window of
`raw_image_visible` (top-left corner on even row and column, so the Bayer
phase is kept), split the four Bayer planes using `raw_pattern` and
`color_desc` in the order R, G1, B, G2 (G1 is the green on the red row) and
write a little-endian uint16 file of shape (4, 256, 256) with raw values,
without black-level subtraction (the same convention as the SID crops).
It also writes `manifest.json` and, optionally, colour previews for a visual
check (simple half-resolution demosaic: R, mean of the greens, B; grey-world
balance; gamma 1/2.2).

Usage:
    python tools/extra_camera_crops.py --raw-dir FOLDER [--out data/extra-camera] [--preview DIR]
Requires: numpy, rawpy (pip install -r requirements-optional.txt).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import struct
import sys
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "data", "extra-camera")
DEFAULT_PREVIEW = os.path.join(ROOT, "report", "pages", "extra-camera-preview")
SIDE = 512  # sensor pixels per side
PLANES = ("R", "G1", "B", "G2")

# Shooting settings shared by the four frames (from their metadata).
CAMERA = "Sony ILCE-7RM5 (alpha 7R V)"
ISO = 10000
EXPOSURE_S = 0.001
F_NUMBER = 2.8

# Source frames by SHA-256 of the raw file (the file names are not published).
SOURCES = {
    "frame_a": "8ecac86055b78f6a2beab8e4cda0632542ef473bb0ad08fd4b4d543201e59035",
    "frame_b": "dba9dd3a11dc534d3dde86d2d1c56da8e6335dc8cb1681a437027b946ebcd936",
    "frame_c": "723c2be64dfada7ea9e6fa891aef962e97280f9cb05add29585aef50101243bf",
}

# Approved windows: top-left corner (row, column) in raw_image_visible, unrotated sensor coordinates.
CROPS = [
    {"crop_id": "extra_01", "source": "frame_a", "row": 3800, "col": 8800, "description": "traffic cone and asphalt"},
    {"crop_id": "extra_02", "source": "frame_a", "row": 200, "col": 8900, "description": "building wall"},
    {"crop_id": "extra_03", "source": "frame_a", "row": 5600, "col": 8800, "description": "asphalt"},
    {"crop_id": "extra_04", "source": "frame_b", "row": 3900, "col": 8860, "description": "striped traffic cone"},
    {"crop_id": "extra_05", "source": "frame_b", "row": 5200, "col": 400, "description": "wet pavement"},
    {"crop_id": "extra_06", "source": "frame_c", "row": 5462, "col": 8000, "description": "brick pavement"},
]

MANIFEST_HEAD = {
    "source": "Night photos taken with a " + CAMERA + " at ISO 10000; six crops of 512 x 512 sensor pixels, four Bayer planes each.",
    "license": "CC BY 4.0",
    "credit": "anonymous photographer, used with permission",
    "note": ("The crops show no people, plates, phone numbers, readable text or logos. The full photos are not published. "
             "There is no long-exposure reference: these crops support only no-reference, exploratory measurements."),
}


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_sources(raw_dir: str) -> dict:
    """Map each source key to its raw file in raw_dir by SHA-256."""
    wanted = {v: k for k, v in SOURCES.items()}
    found = {}
    paths = sorted(set(glob.glob(os.path.join(raw_dir, "*.ARW")) + glob.glob(os.path.join(raw_dir, "*.arw"))))
    for path in paths:
        key = wanted.get(sha256_file(path))
        if key:
            found[key] = path
    missing = sorted(set(SOURCES) - set(found))
    if missing:
        sys.exit(f"Source frames not found in the raw folder (by SHA-256): {', '.join(missing)}")
    return found


def even(v: int) -> int:
    """Nearest even value (ties go down), so the window keeps the Bayer phase of the frame."""
    return int(v) - (int(v) % 2)


def split_planes(window: np.ndarray, pattern: np.ndarray, desc: str, black: list) -> tuple[np.ndarray, list, str]:
    """Planes (4, H/2, W/2) in the order R, G1, B, G2, their black levels and the CFA pattern of the window."""
    slots = {}
    greens = []
    for dy in range(2):
        for dx in range(2):
            ch = int(pattern[dy, dx])
            name = desc[ch]
            if name == "G":
                greens.append((dy, dx, ch))
            else:
                slots[name] = (dy, dx, ch)
    if sorted(slots) != ["B", "R"] or len(greens) != 2:
        raise ValueError(f"unexpected CFA: pattern {pattern.tolist()}, colours {desc}")
    r_row = slots["R"][0]
    g1 = next(g for g in greens if g[0] == r_row)
    g2 = next(g for g in greens if g[0] != r_row)
    order = [slots["R"], g1, slots["B"], g2]
    planes = np.stack([window[dy::2, dx::2] for dy, dx, _ in order]).astype("<u2")
    blacks = [float(black[ch]) for _, _, ch in order]
    cfa = "".join(desc[int(pattern[dy, dx])] for dy in range(2) for dx in range(2))
    return planes, blacks, cfa


def png_rgb(img: np.ndarray, path: str) -> None:
    """8-bit RGB PNG from an (H, W, 3) array in [0, 1]."""
    a = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)


def preview_rgb(planes: np.ndarray, blacks: list, white: float) -> np.ndarray:
    """Half-resolution colour image of the four planes: grey-world balance, 99.5th-percentile white, gamma 1/2.2."""
    lin = [(planes[i].astype(np.float64) - blacks[i]) / (white - blacks[i]) for i in range(4)]
    rgb = np.stack([lin[0], 0.5 * (lin[1] + lin[3]), lin[2]], axis=-1)
    means = np.maximum(rgb.reshape(-1, 3).mean(axis=0), 1e-9)
    rgb = rgb * (means.mean() / means)
    top = float(np.percentile(rgb, 99.5)) or 1.0
    return np.clip(rgb / top, 0.0, 1.0) ** (1.0 / 2.2)


def write_crlf_json(path: str, data) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    with open(path, "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", required=True, help="folder with the raw frames")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output folder (default data/extra-camera)")
    parser.add_argument("--preview", default=DEFAULT_PREVIEW, help="folder for colour previews ('' to skip)")
    args = parser.parse_args()
    try:
        import rawpy
    except ImportError:
        sys.exit("rawpy is not installed: pip install -r requirements-optional.txt")

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    if args.preview:
        os.makedirs(args.preview, exist_ok=True)
    sources = find_sources(args.raw_dir)
    entries = []
    for spec in CROPS:
        row, col = even(spec["row"]), even(spec["col"])
        with rawpy.imread(sources[spec["source"]]) as raw:
            visible = raw.raw_image_visible
            if row + SIDE > visible.shape[0] or col + SIDE > visible.shape[1]:
                sys.exit(f"{spec['crop_id']}: window outside the frame {visible.shape}")
            window = np.array(visible[row:row + SIDE, col:col + SIDE])
            pattern = np.asarray(raw.raw_pattern)
            desc = raw.color_desc.decode("ascii", "replace")
            black = list(raw.black_level_per_channel)
            white = float(raw.white_level)
        planes, blacks, cfa = split_planes(window, pattern, desc, black)
        name = f"{spec['crop_id']}.bin"
        path = os.path.join(out, name)
        planes.tofile(path)
        entries.append({
            "file": name,
            "crop_id": spec["crop_id"],
            "description": spec["description"],
            "camera": CAMERA,
            "iso": ISO,
            "exposure_s": EXPOSURE_S,
            "f_number": F_NUMBER,
            "black_levels": blacks,
            "white_level": white,
            "cfa_pattern": cfa,
            "shape": list(planes.shape),
            "dtype": "uint16 little-endian",
            "sha256": sha256_file(path),
        })
        moved = (row, col) != (spec["row"], spec["col"])
        print(f"{spec['crop_id']}: planes {'/'.join(PLANES)}, CFA {cfa}, shape {planes.shape}"
              + (f", corner moved to ({row}, {col})" if moved else ", corner kept"))
        if args.preview:
            img = preview_rgb(planes, blacks, white)
            png_rgb(np.repeat(np.repeat(img, 2, axis=0), 2, axis=1), os.path.join(args.preview, f"{spec['crop_id']}.png"))
    manifest = dict(MANIFEST_HEAD)
    manifest["planes_order"] = list(PLANES)
    manifest["crops"] = entries
    write_crlf_json(os.path.join(out, "manifest.json"), manifest)
    print(f"Written {len(entries)} crops and manifest.json in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
