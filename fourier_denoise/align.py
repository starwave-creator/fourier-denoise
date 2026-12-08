"""Alignment audit of short/long pairs by phase correlation."""

from __future__ import annotations

import numpy as np

from .config import ALIGN_MAX_SHIFT, ALIGN_SMOOTH_SIGMA
from .filters_space import gaussian_blur


def _parabolic(c_minus: float, c0: float, c_plus: float) -> float:
    den = c_minus - 2.0 * c0 + c_plus
    if den == 0:
        return 0.0
    return 0.5 * (c_minus - c_plus) / den


def phase_correlation(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Shift (dy, dx) that best maps b onto a, with sub-pixel refinement, and the peak height."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-12
    corr = np.real(np.fft.ifft2(cross))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = _parabolic(corr[(iy - 1) % h, ix], corr[iy, ix], corr[(iy + 1) % h, ix])
    dx = _parabolic(corr[iy, (ix - 1) % w], corr[iy, ix], corr[iy, (ix + 1) % w])
    sy = iy + dy
    sx = ix + dx
    if sy > h / 2:
        sy -= h
    if sx > w / 2:
        sx -= w
    return float(sy), float(sx), float(corr[iy, ix])


def audit_crop(y: np.ndarray, x: np.ndarray) -> dict:
    """y, x: (4, H, W) gain-scaled short and long exposures."""
    a = gaussian_blur(y.mean(axis=0), ALIGN_SMOOTH_SIGMA)
    b = gaussian_blur(x.mean(axis=0), ALIGN_SMOOTH_SIGMA)
    dy, dx, peak = phase_correlation(a, b)
    shift = float(np.hypot(dy, dx))
    return {"dy": dy, "dx": dx, "shift": shift, "peak": peak, "excluded": shift > ALIGN_MAX_SHIFT}
