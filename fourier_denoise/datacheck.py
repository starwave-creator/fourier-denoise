"""Integrity check of the crop files against the manifest."""

from __future__ import annotations

import os

import numpy as np

from .io import crop_id, load_manifest, read_raw, sha256_file

EXPECTED_SHAPE = (2, 4, 256, 256)
EXPECTED_BLACK = 512.0
EXPECTED_WHITE = 16383.0
EXPECTED_CROPS = 48


def check_data(data_dir: str) -> dict:
    """Return a report with the problems found (empty list when everything matches)."""
    problems: list[str] = []
    manifest_path = os.path.join(data_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return {"crops_checked": 0, "scenes": 0, "problems": ["manifest.json not found"], "crops": []}
    manifest = load_manifest(data_dir)
    entries = manifest.get("crops", [])
    if len(entries) != EXPECTED_CROPS:
        problems.append(f"manifest lists {len(entries)} crops, expected {EXPECTED_CROPS}")
    excluded = set(manifest.get("selection", {}).get("excluded_misaligned_scenes", []))
    rows = []
    for entry in entries:
        name = entry.get("file", "?")
        path = os.path.join(data_dir, name)
        shape = tuple(int(v) for v in entry.get("shape", []))
        if shape != EXPECTED_SHAPE:
            problems.append(f"{name}: shape {shape}, expected {EXPECTED_SHAPE}")
        if str(entry.get("scene")) in excluded:
            problems.append(f"{name}: scene {entry.get('scene')} is in the excluded list")
        if not os.path.isfile(path):
            problems.append(f"{name}: missing")
            continue
        size = os.path.getsize(path)
        expected_size = int(np.prod(EXPECTED_SHAPE)) * 2
        if size != expected_size:
            problems.append(f"{name}: {size} bytes, expected {expected_size}")
            continue
        for key in ("black_levels_short", "black_levels_long"):
            if any(float(v) != EXPECTED_BLACK for v in entry.get(key, [])) or len(entry.get(key, [])) != 4:
                problems.append(f"{name}: {key} {entry.get(key)}, expected four values of {EXPECTED_BLACK:g}")
        white = float(entry.get("white_level", -1))
        if white != EXPECTED_WHITE:
            problems.append(f"{name}: white level {white:g}, expected {EXPECTED_WHITE:g}")
        raw = read_raw(data_dir, entry)
        if int(raw.max()) > white:
            problems.append(f"{name}: raw maximum {int(raw.max())} above the white level")
        rows.append(
            {
                "crop": crop_id(entry),
                "scene": str(entry["scene"]),
                "ratio": int(entry["ratio"]),
                "iso": int(entry["iso"]),
                "sha256": sha256_file(path),
                "short_raw_min": int(raw[0].min()),
                "short_raw_max": int(raw[0].max()),
                "long_raw_min": int(raw[1].min()),
                "long_raw_max": int(raw[1].max()),
                "long_saturated_fraction": float(np.mean(raw[1] >= white)),
            }
        )
    scenes = sorted({row["scene"] for row in rows})
    return {
        "crops_checked": len(rows),
        "scenes": len(scenes),
        "problems": problems,
        "manifest_sha256": sha256_file(manifest_path),
        "crops": rows,
    }
