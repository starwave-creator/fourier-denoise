"""Frequency-domain filters: ideal, Gaussian, Butterworth and two Wiener variants.

Each plane is extended by mirror symmetry to twice its size (half-sample
symmetric, so the extension is periodic and has no jump at the borders),
transformed with the real FFT, multiplied by a transfer function H(u, v) and
transformed back; the original quadrant is returned. Multiplying by H in
frequency is the same as a circular convolution of the extension, that is, a
convolution of the plane with mirror boundaries (convolution theorem).

Radial frequency rho = sqrt(u^2 + v^2) is measured in cycles per pixel.
"""

from __future__ import annotations

import numpy as np


def mirror_extend(x: np.ndarray) -> np.ndarray:
    """[[x, fliplr(x)], [flipud(x), flip(x)]]: periodic, symmetric extension of size 2H x 2W."""
    top = np.concatenate([x, x[:, ::-1]], axis=1)
    return np.concatenate([top, top[::-1, :]], axis=0)


class Spectrum:
    """Real FFT of the mirror extension of a plane, with its frequency grid."""

    def __init__(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        self.shape = x.shape
        ext = mirror_extend(x)
        self.ext_shape = ext.shape
        self.coeffs = np.fft.rfft2(ext)
        fy = np.fft.fftfreq(ext.shape[0])[:, None]
        fx = np.fft.rfftfreq(ext.shape[1])[None, :]
        self.rho = np.sqrt(fy * fy + fx * fx)
        self.size = ext.size

    def apply(self, transfer: np.ndarray) -> np.ndarray:
        out = np.fft.irfft2(self.coeffs * transfer, s=self.ext_shape)
        return out[: self.shape[0], : self.shape[1]]

    def periodogram(self) -> np.ndarray:
        """|Y|^2 / number of samples of the extension (white noise of variance s2 gives s2 * mirror_factor)."""
        return (np.abs(self.coeffs) ** 2) / self.size


def mirror_factor(ext_shape: tuple[int, int]) -> np.ndarray:
    """Expected periodogram of the mirror extension of unit white noise (rfft layout).

    Along each axis the factor is 2 at frequency 0, 0 at the Nyquist index
    (the symmetric extension has no energy there) and 1 elsewhere.
    """
    def axis_factor(n: int, half: bool) -> np.ndarray:
        k = np.arange(n // 2 + 1) if half else np.arange(n)
        f = np.ones(k.size)
        f[k == 0] = 2.0
        f[k == n // 2] = 0.0
        return f

    fy = axis_factor(ext_shape[0], False)[:, None]
    fx = axis_factor(ext_shape[1], True)[None, :]
    return fy * fx


def ideal_transfer(rho: np.ndarray, cutoff: float) -> np.ndarray:
    return (rho <= cutoff).astype(np.float64)


def gaussian_transfer(rho: np.ndarray, sigma: float) -> np.ndarray:
    """Transfer function of a Gaussian of standard deviation sigma pixels."""
    return np.exp(-2.0 * np.pi**2 * sigma**2 * rho**2)


def butterworth_transfer(rho: np.ndarray, cutoff: float, order: int) -> np.ndarray:
    return 1.0 / (1.0 + (rho / cutoff) ** (2 * order))


def smooth_spectrum(power: np.ndarray, ext_shape: tuple[int, int], bins: float) -> np.ndarray:
    """Circular Gaussian smoothing of a periodogram (rfft layout) over `bins` frequency bins."""
    full = _rfft_to_full(power, ext_shape)
    radius = int(np.ceil(4 * bins))
    t = np.arange(-radius, radius + 1)
    k = np.exp(-0.5 * (t / bins) ** 2)
    k /= k.sum()
    out = np.zeros_like(full)
    for i, w in enumerate(k):
        out += w * np.roll(full, i - radius, axis=0)
    full = out
    out = np.zeros_like(full)
    for i, w in enumerate(k):
        out += w * np.roll(full, i - radius, axis=1)
    return out[:, : ext_shape[1] // 2 + 1]


def _rfft_to_full(half: np.ndarray, ext_shape: tuple[int, int]) -> np.ndarray:
    """Rebuild the full Hermitian-symmetric power grid from the rfft half."""
    h, w = ext_shape
    full = np.empty((h, w))
    full[:, : w // 2 + 1] = half
    idx_y = (-np.arange(h)) % h
    for kx in range(w // 2 + 1, w):
        full[:, kx] = half[idx_y, w - kx]
    return full


def wiener_transfer(power_smoothed: np.ndarray, noise: np.ndarray, alpha: float) -> np.ndarray:
    """H = max(0, 1 - alpha * N / P); bins where P is zero keep H = 0 unless N is zero too."""
    with np.errstate(divide="ignore", invalid="ignore"):
        h = 1.0 - alpha * noise / power_smoothed
    h = np.where(power_smoothed > 0, h, np.where(noise > 0, 0.0, 1.0))
    return np.clip(h, 0.0, 1.0)


def interpolate_shape(shape256: np.ndarray, ext_shape: tuple[int, int]) -> np.ndarray:
    """Map a periodic spectral shape measured on an H x W grid onto the rfft grid of the 2H x 2W extension.

    The shape is a function of (u, v) in cycles per pixel; the extension
    samples (u, v) twice as finely, so values are linearly interpolated
    on the periodic grid.
    """
    h, w = shape256.shape
    fy = np.fft.fftfreq(ext_shape[0])
    fx = np.fft.rfftfreq(ext_shape[1])
    py = (fy * h) % h
    px = (fx * w) % w
    y0 = np.floor(py).astype(int)
    x0 = np.floor(px).astype(int)
    ty = (py - y0)[:, None]
    tx = (px - x0)[None, :]
    y1 = (y0 + 1) % h
    x1 = (x0 + 1) % w
    s = shape256
    return ((1 - ty) * (1 - tx) * s[np.ix_(y0, x0)] + (1 - ty) * tx * s[np.ix_(y0, x1)]
            + ty * (1 - tx) * s[np.ix_(y1, x0)] + ty * tx * s[np.ix_(y1, x1)])


def radial_profile(power: np.ndarray, rho: np.ndarray, bins: int, rho_max: float = 0.5, weights: np.ndarray | None = None):
    """Mean of `power` in `bins` equal rings of rho up to rho_max. Returns (centers, means)."""
    edges = np.linspace(0.0, rho_max, bins + 1)
    idx = np.digitize(rho.ravel(), edges) - 1
    valid = (idx >= 0) & (idx < bins)
    if weights is None:
        weights = np.ones_like(power)
    wv = weights.ravel()[valid]
    pv = power.ravel()[valid] * wv
    sums = np.bincount(idx[valid], weights=pv, minlength=bins)
    counts = np.bincount(idx[valid], weights=wv, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = sums / counts
    return 0.5 * (edges[1:] + edges[:-1]), means
