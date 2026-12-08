"""Reading the crop manifest and the raw crops, and normalizing raw values.

Each crop file is little-endian uint16 with shape (2, 4, H, W):
index 0 is the short (noisy) exposure, index 1 the long (reference) exposure;
the second axis holds the Bayer planes R, G1, B, G2. Values are raw sensor
numbers without black-level subtraction.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(PACKAGE_ROOT, "data", "sid-crops")
DEFAULT_RESULTS_DIR = os.path.join(PACKAGE_ROOT, "results")
PLANES = ("R", "G1", "B", "G2")


def data_dir_from(value: str | None) -> str:
    """Resolve the data folder: explicit value, then FOURIER_DENOISE_DATA, then ./data/sid-crops."""
    if value:
        return os.path.abspath(value)
    env = os.environ.get("FOURIER_DENOISE_DATA")
    if env:
        return os.path.abspath(env)
    return DEFAULT_DATA_DIR


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "manifest.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_raw(data_dir: str, entry: dict) -> np.ndarray:
    """Return the crop as an array of shape entry['shape'] and dtype uint16."""
    shape = tuple(int(v) for v in entry["shape"])
    path = os.path.join(data_dir, entry["file"])
    raw = np.fromfile(path, dtype="<u2")
    expected = int(np.prod(shape))
    if raw.size != expected:
        raise ValueError(f"{entry['file']}: {raw.size} values, expected {expected}")
    return raw.reshape(shape)


def normalize(raw: np.ndarray, black: np.ndarray | float, white: float) -> np.ndarray:
    """(raw - black) / (white - black) as float64; values below black stay negative."""
    black = np.asarray(black, dtype=np.float64)
    if black.ndim == 1:
        black = black[:, None, None]
    return (raw.astype(np.float64) - black) / (float(white) - black)


@dataclass
class Crop:
    """One crop: normalized short and long exposures, shape (4, H, W) each."""

    crop_id: str
    scene: str
    ratio: int
    iso: int
    f_number: float
    short_exposure_s: float
    long_exposure_s: float
    short: np.ndarray = field(repr=False)
    long: np.ndarray = field(repr=False)


def crop_id(entry: dict) -> str:
    return os.path.splitext(os.path.basename(entry["file"]))[0]


def load_crops(data_dir: str) -> list[Crop]:
    manifest = load_manifest(data_dir)
    crops = []
    for entry in manifest["crops"]:
        raw = read_raw(data_dir, entry)
        white = float(entry["white_level"])
        crops.append(
            Crop(
                crop_id=crop_id(entry),
                scene=str(entry["scene"]),
                ratio=int(entry["ratio"]),
                iso=int(entry["iso"]),
                f_number=float(entry["f_number"]),
                short_exposure_s=float(entry["short_exposure_s"]),
                long_exposure_s=float(entry["long_exposure_s"]),
                short=normalize(raw[0], entry["black_levels_short"], white),
                long=normalize(raw[1], entry["black_levels_long"], white),
            )
        )
    return crops
