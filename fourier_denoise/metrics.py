"""Quality metrics on linear raw data: PSNR, SSIM, zone errors and error per radial band."""

from __future__ import annotations

import numpy as np

from .config import BAND_EDGES, EDGE_TOP, FLAT_BOTTOM, MASK_SMOOTH_SIGMA, SSIM_K1, SSIM_K2, SSIM_SIGMA
from .filters_space import gaussian_blur, gaussian_kernel


def psnr_from_mse(mse: float | np.ndarray, peak: float = 1.0):
    return 10.0 * np.log10(peak * peak / np.asarray(mse, dtype=np.float64))


def zone_masks(reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed edge and flat masks of a crop from its reference (4, H, W), and the gradient magnitude."""
    g = gaussian_blur(reference.mean(axis=0), MASK_SMOOTH_SIGMA)
    gy, gx = np.gradient(g)
    mag = np.hypot(gy, gx)
    edge = mag >= np.quantile(mag, 1.0 - EDGE_TOP)
    flat = mag <= np.quantile(mag, FLAT_BOTTOM)
    return edge, flat, mag


def sse_parts(estimate: np.ndarray, reference: np.ndarray, valid: np.ndarray, edge: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """Sum of squared errors and pixel counts over (all, edge, flat) valid pixels: [sse, n, sse_e, n_e, sse_f, n_f]."""
    err = (estimate - reference) ** 2
    out = np.empty(6)
    for i, m in enumerate((valid, valid & edge, valid & flat)):
        out[2 * i] = float(err[m].sum())
        out[2 * i + 1] = float(m.sum())
    return out


def _filter_same(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    radius = kernel.size // 2
    xp = np.pad(x, radius, mode="symmetric")
    h, w = x.shape
    tmp = np.zeros((xp.shape[0], w))
    for i, c in enumerate(kernel):
        tmp += c * xp[:, i:i + w]
    out = np.zeros((h, w))
    for i, c in enumerate(kernel):
        out += c * tmp[i:i + h, :]
    return out


def ssim(estimate: np.ndarray, reference: np.ndarray, data_range: float, valid: np.ndarray | None = None) -> float:
    """Mean SSIM of one plane over the valid pixels (Gaussian window, sigma 1.5, mirror boundaries)."""
    k = gaussian_kernel(SSIM_SIGMA, radius_factor=3.5)
    c1 = (SSIM_K1 * data_range) ** 2
    c2 = (SSIM_K2 * data_range) ** 2
    mx = _filter_same(estimate, k)
    my = _filter_same(reference, k)
    sxx = _filter_same(estimate * estimate, k) - mx * mx
    syy = _filter_same(reference * reference, k) - my * my
    sxy = _filter_same(estimate * reference, k) - mx * my
    num = (2 * mx * my + c1) * (2 * sxy + c2)
    den = (mx * mx + my * my + c1) * (sxx + syy + c2)
    smap = num / den
    return float(np.mean(smap if valid is None else smap[valid]))


def band_energy(error_plane: np.ndarray) -> np.ndarray:
    """Energy of the error spectrum in the 8 radial bands (the last takes the corners above 0.5)."""
    spec = np.abs(np.fft.fft2(error_plane)) ** 2
    fy = np.fft.fftfreq(error_plane.shape[0])[:, None]
    fx = np.fft.fftfreq(error_plane.shape[1])[None, :]
    rho = np.sqrt(fy * fy + fx * fx)
    edges = list(BAND_EDGES)
    out = np.zeros(len(edges) - 1)
    for i in range(len(edges) - 1):
        upper = edges[i + 1] if i < len(edges) - 2 else np.inf
        out[i] = float(spec[(rho >= edges[i]) & (rho < upper)].sum())
    return out
