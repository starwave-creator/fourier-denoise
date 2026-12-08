"""Constants fixed in PROTOCOL.md: seeds, thresholds and parameter grids."""

from __future__ import annotations

import numpy as np

BASE_SEED = 20261208

# One fixed tag per use of randomness (PROTOCOL.md, header).
SEED_TAGS = {
    "bootstrap": 1,
    "sure_probe": 2,
    "synthetic_noise": 3,
    "permutation": 4,
    "synthetic_scene": 5,
    "tests": 6,
}


def rng(tag: str, *extra: int) -> np.random.Generator:
    """Random generator derived from the base seed, a fixed tag and optional integers."""
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, SEED_TAGS[tag], *[int(e) for e in extra]]))


# Data (Sections 1 and 2).
GAIN_RANGE = (0.002, 0.90)  # long-exposure values used to fit the exposure gain
SATURATION = 0.98  # reference values at or above this are left out of the metrics
ALIGN_MAX_SHIFT = 0.5  # plane pixels
ALIGN_SMOOTH_SIGMA = 1.0

# Noise calibration (Section 3).
CALIB_BINS = 16
CALIB_MAX_LONG = 0.90
OUTLIER_SIGMAS = 6.0

# Masks and metrics (Section 7).
EDGE_TOP = 0.15
FLAT_BOTTOM = 0.50
MASK_SMOOTH_SIGMA = 1.0
SSIM_SIGMA = 1.5
SSIM_K1 = 0.01
SSIM_K2 = 0.03
SSIM_RANGE_PERCENTILE = 99.5
BAND_EDGES = tuple(np.round(np.arange(0.0, 0.5 + 1e-9, 0.0625), 4))  # 8 bands; the last one takes the corners
TIMING_REPEATS = 5

# Statistics (Section 8).
BOOTSTRAP_RESAMPLES = 10_000
PERMUTATIONS = 10_000
ALPHA = 0.05
ISO_BINS = {"low": (0, 500), "medium": (800, 2000), "high": (4000, 10**9)}

# Hypothesis thresholds (Section 9).
H4_MAX_GAP_DB = 0.5
H5_LOW_BAND = (0.0, 0.125)
H5_HIGH_BAND = (0.375, 0.5)
H5_TILE = 32
CONTROL_SIGMA_MIN = 1.5
CONTROL_MAX_DB = 0.05
KS_CLOSE = 0.05

# Selection (Section 6).
PHYSICAL_BINS = 64
PHYSICAL_SMOOTH = 3
PHYSICAL_BUTTERWORTH_ORDER = 2
SURE_EPS = 1e-3
WIENER_SMOOTH_BINS = 1.5
GAT_LAMBDA_MAX = 200.0
GAT_HERMITE_NODES = 32

# Parameter grids (Section 5).
IDEAL_CUTOFFS = (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.50, 0.71)
GAUSS_SIGMAS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0, 4.0)
BUTTER_CUTOFFS = IDEAL_CUTOFFS[:-1]
BUTTER_ORDERS = (1, 2, 4, 8)
WIENER_ALPHAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0)
MEDIAN_WINDOWS = (3, 5, 7)
NLM_PATCHES = (3, 5)
NLM_SEARCH = (11, 21)
NLM_FACTORS = (0.3, 0.45, 0.6, 0.8, 1.0, 1.3)
WAVELETS = ("haar", "d4")
WAVELET_LEVELS = (1, 2, 3, 4, 5)

FOURIER_METHODS = ("ideal", "gaussian", "butterworth", "wiener_measured", "wiener_white")
SPACE_METHODS = ("blur", "median", "nlm")
WAVELET_METHODS = ("wavelet_haar", "wavelet_d4")
ALL_METHODS = FOURIER_METHODS + SPACE_METHODS + WAVELET_METHODS
DOMAINS = ("linear", "vst")

METHOD_LABELS = {
    "noisy": "Noisy input",
    "ideal": "Ideal low-pass",
    "gaussian": "Gaussian low-pass",
    "butterworth": "Butterworth",
    "wiener_measured": "Wiener (measured spectrum)",
    "wiener_white": "Wiener (white noise)",
    "blur": "Gaussian blur",
    "median": "Median",
    "nlm": "Non-local means",
    "wavelet_haar": "Wavelet (Haar)",
    "wavelet_d4": "Wavelet (D4)",
}


def method_grid(method: str) -> list[tuple]:
    """List of parameter tuples swept for a method, in a fixed order."""
    if method == "ideal":
        return [(c,) for c in IDEAL_CUTOFFS]
    if method in ("gaussian", "blur"):
        return [(s,) for s in GAUSS_SIGMAS]
    if method == "butterworth":
        return [(c, n) for c in BUTTER_CUTOFFS for n in BUTTER_ORDERS]
    if method in ("wiener_measured", "wiener_white"):
        return [(a,) for a in WIENER_ALPHAS]
    if method == "median":
        return [(w,) for w in MEDIAN_WINDOWS]
    if method == "nlm":
        return [(p, s, c) for p in NLM_PATCHES for s in NLM_SEARCH for c in NLM_FACTORS]
    if method in ("wavelet_haar", "wavelet_d4"):
        return [(j,) for j in WAVELET_LEVELS]
    raise KeyError(method)


def iso_bin(iso: int) -> str:
    for name, (lo, hi) in ISO_BINS.items():
        if lo <= iso <= hi:
            return name
    return "other"
