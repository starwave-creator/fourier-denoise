"""Spatial-domain filters: Gaussian blur, median and non-local means (plain NumPy).

Boundaries use the half-sample symmetric (mirror) extension, the same one the
frequency-domain filters use, so the two families are comparable.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def gaussian_kernel(sigma: float, radius_factor: float = 5.0) -> np.ndarray:
    """Sampled Gaussian, radius ceil(radius_factor * sigma), normalized to sum 1."""
    radius = max(1, int(math.ceil(radius_factor * sigma)))
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def _convolve_axis(x: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    radius = kernel.size // 2
    pad = [(0, 0)] * x.ndim
    pad[axis] = (radius, radius)
    xp = np.pad(x, pad, mode="symmetric")
    n = x.shape[axis]
    out = np.zeros_like(x, dtype=np.float64)
    for i, w in enumerate(kernel):
        out += w * np.take(xp, np.arange(i, i + n), axis=axis)
    return out


def gaussian_blur(x: np.ndarray, sigma: float, radius_factor: float = 5.0) -> np.ndarray:
    """Separable Gaussian blur with mirror boundaries."""
    if sigma <= 0:
        return np.array(x, dtype=np.float64)
    k = gaussian_kernel(sigma, radius_factor)
    return _convolve_axis(_convolve_axis(np.asarray(x, dtype=np.float64), k, 0), k, 1)


def median_filter(x: np.ndarray, window: int) -> np.ndarray:
    """Square median filter with mirror boundaries."""
    r = window // 2
    xp = np.pad(np.asarray(x, dtype=np.float64), r, mode="symmetric")
    return np.median(sliding_window_view(xp, (window, window)), axis=(-2, -1))


def _box_mean(d: np.ndarray, size: int, out_shape: tuple[int, int]) -> np.ndarray:
    """Mean over size x size windows of d (valid part), via an integral image."""
    c = np.zeros((d.shape[0] + 1, d.shape[1] + 1))
    c[1:, 1:] = d.cumsum(0).cumsum(1)
    h, w = out_shape
    s = c[size:size + h, size:size + w] - c[:h, size:size + w] - c[size:size + h, :w] + c[:h, :w]
    return s / (size * size)


def nlm(x: np.ndarray, sigma: float, patch: int, search: int, factors) -> dict:
    """Non-local means for several filtering strengths at once.

    Weights are exp(-max(d2 - 2 sigma^2, 0) / h^2), with d2 the mean squared
    difference between the patch around a pixel and the patch around a
    candidate in the search window, and h = factor * sigma.
    Returns {factor: denoised image}.
    """
    x = np.asarray(x, dtype=np.float64)
    h_img, w_img = x.shape
    rp, rs = patch // 2, search // 2
    xp = np.pad(x, rp + rs, mode="symmetric")
    span_h, span_w = h_img + 2 * rp, w_img + 2 * rp
    core = xp[rs:rs + span_h, rs:rs + span_w]
    acc = {f: np.zeros_like(x) for f in factors}
    wsum = {f: np.zeros_like(x) for f in factors}
    two_s2 = 2.0 * sigma * sigma
    inv_h2 = {f: 1.0 / (f * sigma) ** 2 for f in factors}
    for dy in range(-rs, rs + 1):
        for dx in range(-rs, rs + 1):
            shifted = xp[rs + dy:rs + dy + span_h, rs + dx:rs + dx + span_w]
            d2 = _box_mean((core - shifted) ** 2, patch, (h_img, w_img))
            excess = np.maximum(d2 - two_s2, 0.0)
            value = shifted[rp:rp + h_img, rp:rp + w_img]
            for f in factors:
                weight = np.exp(-excess * inv_h2[f])
                acc[f] += weight * value
                wsum[f] += weight
    return {f: acc[f] / wsum[f] for f in factors}
