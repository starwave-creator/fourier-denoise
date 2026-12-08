"""Orthogonal wavelet shrinkage (Haar and Daubechies D4) with BayesShrink thresholds.

The 2-D discrete wavelet transform is periodized and applied to the mirror
extension of the plane (as for the Fourier filters), so the periodic wrap
does not create a jump at the borders. D4 is the 4-tap Daubechies wavelet
(called "db2" in PyWavelets).

BayesShrink (Chang, Yu and Vetterli, 2000): in each detail subband with
coefficients w and noise standard deviation sigma, the threshold is
T = sigma^2 / sigma_x with sigma_x = sqrt(max(mean(w^2) - sigma^2, 0)), and
the coefficients are soft-thresholded. When sigma_x is 0 the subband is set
to zero.
"""

from __future__ import annotations

import numpy as np

from .filters_freq import mirror_extend

_S3 = np.sqrt(3.0)
LOWPASS = {
    "haar": np.array([1.0, 1.0]) / np.sqrt(2.0),
    "d4": np.array([1.0 + _S3, 3.0 + _S3, 3.0 - _S3, 1.0 - _S3]) / (4.0 * np.sqrt(2.0)),
}


def _highpass(h: np.ndarray) -> np.ndarray:
    n = h.size
    return np.array([(-1) ** k * h[n - 1 - k] for k in range(n)])


def _analysis(x: np.ndarray, h: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    g = _highpass(h)
    lo = sum(c * np.roll(x, -k, axis=axis) for k, c in enumerate(h))
    hi = sum(c * np.roll(x, -k, axis=axis) for k, c in enumerate(g))
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(0, None, 2)
    return lo[tuple(sl)], hi[tuple(sl)]


def _synthesis(lo: np.ndarray, hi: np.ndarray, h: np.ndarray, axis: int) -> np.ndarray:
    g = _highpass(h)
    shape = list(lo.shape)
    shape[axis] *= 2
    ul = np.zeros(shape)
    uh = np.zeros(shape)
    sl = [slice(None)] * lo.ndim
    sl[axis] = slice(0, None, 2)
    ul[tuple(sl)] = lo
    uh[tuple(sl)] = hi
    return sum(c * np.roll(ul, k, axis=axis) for k, c in enumerate(h)) + sum(c * np.roll(uh, k, axis=axis) for k, c in enumerate(g))


def dwt2(x: np.ndarray, wavelet: str, levels: int):
    """Returns (approximation, [(LH, HL, HH) from finest to coarsest])."""
    h = LOWPASS[wavelet]
    a = np.asarray(x, dtype=np.float64)
    details = []
    for _ in range(levels):
        lo, hi = _analysis(a, h, axis=1)
        ll, lh = _analysis(lo, h, axis=0)
        hl, hh = _analysis(hi, h, axis=0)
        details.append((lh, hl, hh))
        a = ll
    return a, details


def idwt2(approx: np.ndarray, details, wavelet: str) -> np.ndarray:
    h = LOWPASS[wavelet]
    a = approx
    for lh, hl, hh in reversed(details):
        lo = _synthesis(a, lh, h, axis=0)
        hi = _synthesis(hl, hh, h, axis=0)
        a = _synthesis(lo, hi, h, axis=1)
    return a


def bayes_shrink(w: np.ndarray, sigma: float) -> np.ndarray:
    var_x = max(float(np.mean(w * w)) - sigma * sigma, 0.0)
    if var_x <= 0.0:
        return np.zeros_like(w)
    t = sigma * sigma / np.sqrt(var_x)
    return np.sign(w) * np.maximum(np.abs(w) - t, 0.0)


def wavelet_denoise(x: np.ndarray, sigma: float, wavelet: str, levels: int) -> np.ndarray:
    ext = mirror_extend(np.asarray(x, dtype=np.float64))
    approx, details = dwt2(ext, wavelet, levels)
    shrunk = [tuple(bayes_shrink(band, sigma) for band in level) for level in details]
    out = idwt2(approx, shrunk, wavelet)
    return out[: x.shape[0], : x.shape[1]]
