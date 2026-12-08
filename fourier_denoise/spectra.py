"""Power spectra of noise residuals: the measured noise shape for the Wiener filter and the whiteness tests (H5)."""

from __future__ import annotations

import numpy as np

from .config import H5_HIGH_BAND, H5_LOW_BAND, H5_TILE


def masked_periodogram(r: np.ndarray, w: np.ndarray) -> np.ndarray:
    """|FFT(w r)|^2 / sum(w^2): flat and equal to the variance for white noise, whatever the mask."""
    return np.abs(np.fft.fft2(r * w)) ** 2 / float(np.sum(w * w))


def normalize_shape(power: np.ndarray) -> np.ndarray:
    """Scale a periodogram to mean 1 over all bins except DC; DC is set to 1."""
    out = power.copy()
    out[0, 0] = np.nan
    out /= np.nanmean(out)
    out[0, 0] = 1.0
    return out


def _rho(shape: tuple[int, int]) -> np.ndarray:
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return np.sqrt(fy * fy + fx * fx)


def band_ratio_log2(power: np.ndarray) -> float:
    """log2(mean power in the low band / mean power in the high band); DC excluded."""
    rho = _rho(power.shape)
    low = (rho > H5_LOW_BAND[0]) & (rho <= H5_LOW_BAND[1])
    high = (rho >= H5_HIGH_BAND[0]) & (rho <= H5_HIGH_BAND[1])
    return float(np.log2(power[low].mean() / power[high].mean()))


def axis_ratio(power: np.ndarray) -> float:
    """Mean power on the two frequency axes (row and column patterns) over the mean elsewhere; DC excluded."""
    axes = np.zeros(power.shape, dtype=bool)
    axes[0, :] = True
    axes[:, 0] = True
    axes[0, 0] = False
    rest = ~axes
    rest[0, 0] = False
    return float(power[axes].mean() / power[rest].mean())


def hann_periodogram(t: np.ndarray) -> np.ndarray:
    win = np.outer(np.hanning(t.shape[0]), np.hanning(t.shape[1]))
    return np.abs(np.fft.fft2((t - t.mean()) * win)) ** 2 / float(np.sum(win * win))


def flat_tile_spectrum(z: np.ndarray, gradient: np.ndarray, valid: np.ndarray) -> np.ndarray | None:
    """Mean Hann periodogram of the 32 x 32 tiles whose mean reference gradient is in the lowest third."""
    t = H5_TILE
    h, w = z.shape
    tiles, grads = [], []
    for y0 in range(0, h - t + 1, t):
        for x0 in range(0, w - t + 1, t):
            if not valid[y0:y0 + t, x0:x0 + t].all():
                continue
            tiles.append(z[y0:y0 + t, x0:x0 + t])
            grads.append(float(gradient[y0:y0 + t, x0:x0 + t].mean()))
    if len(tiles) < 3:
        return None
    limit = np.quantile(grads, 1.0 / 3.0)
    chosen = [tl for tl, g in zip(tiles, grads) if g <= limit]
    return np.mean([hann_periodogram(tl) for tl in chosen], axis=0)


def radial_mean(power: np.ndarray, bins: int = 32) -> tuple[np.ndarray, np.ndarray]:
    rho = _rho(power.shape)
    edges = np.linspace(0.0, 0.5, bins + 1)
    idx = np.digitize(rho.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < bins) & (rho.ravel() > 0)
    sums = np.bincount(idx[ok], weights=power.ravel()[ok], minlength=bins)
    counts = np.bincount(idx[ok], minlength=bins)
    with np.errstate(invalid="ignore"):
        return 0.5 * (edges[1:] + edges[:-1]), sums / np.maximum(counts, 1)
