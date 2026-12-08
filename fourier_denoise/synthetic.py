"""A test scene made by code, with noise of known parameters.

The scene (values in [0.02, 0.62], linear) has a smooth gradient, flat
patches, sharp disks and bars, a radial star with every orientation and a
band of fine stripes, so it holds low, middle and high spatial frequencies
and both flat and edge zones. It is deterministic: no random numbers are
used to build it.
"""

from __future__ import annotations

import numpy as np

from .config import rng


def scene(size: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) / size
    img = 0.08 + 0.10 * xx + 0.06 * yy  # smooth illumination gradient
    # Flat patches with sharp borders.
    img[int(0.08 * size):int(0.30 * size), int(0.06 * size):int(0.28 * size)] = 0.45
    img[int(0.12 * size):int(0.24 * size), int(0.12 * size):int(0.22 * size)] = 0.25
    # Disks of decreasing size.
    for cx, cy, r, v in ((0.62, 0.18, 0.10, 0.55), (0.82, 0.16, 0.06, 0.40), (0.93, 0.30, 0.03, 0.50)):
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = v
    # Radial star (Siemens star) centred in the lower left quarter.
    cx, cy, radius = 0.28, 0.70, 0.22
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(xx - cx, yy - cy)
    star = (np.sin(16 * ang) > 0) & (rad <= radius)
    img[star] = 0.55
    img[(~star) & (rad <= radius)] = 0.05
    # Vertical bars of increasing frequency in the lower right quarter.
    band = (yy >= 0.55) & (yy <= 0.95) & (xx >= 0.56) & (xx <= 0.96)
    local = (xx - 0.56) / 0.40
    freq = 4 + 28 * local  # cycles across the band, growing to the right
    bars = np.sin(2 * np.pi * freq * local) > 0
    img[band & bars] = 0.50
    img[band & ~bars] = 0.12
    return np.clip(img, 0.02, 0.62)


def poisson_gaussian(clean: np.ndarray, a: float, b: float, seed_extra: int = 0) -> np.ndarray:
    """y = a * Poisson(clean / a) + N(0, b) with a fixed seed."""
    gen = rng("synthetic_scene", seed_extra)
    return a * gen.poisson(np.maximum(clean, 0.0) / a) + gen.normal(0.0, np.sqrt(b), size=clean.shape)


def white_gaussian(clean: np.ndarray, sigma: float, seed_extra: int = 0) -> np.ndarray:
    gen = rng("synthetic_scene", 1000 + seed_extra)
    return clean + gen.normal(0.0, sigma, size=clean.shape)
