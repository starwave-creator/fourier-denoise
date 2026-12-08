"""Poisson-Gaussian noise model of the sensor and its calibration from short/long pairs.

Model per channel c, in normalized short-exposure units:
    Var[s | mu] = a * mu + b,  a = alpha_c * ISO,  b = beta0_c + beta1_c * ISO^2
(the gain grows with ISO; the read noise has a part after the gain stage,
beta0, and a part before it, beta1 * ISO^2).

Each short/long pair gives a gain k fitted by least squares (the nominal
exposure ratios are approximate), the clean short signal mu = l / k, and the
residual r = s - l / k, whose variance is a mu (1 + 1/k) + b (1 + 1/k^2).
"""

from __future__ import annotations

import itertools

import numpy as np

from .config import CALIB_BINS, CALIB_MAX_LONG, GAIN_RANGE, OUTLIER_SIGMAS, rng
from .filters_space import gaussian_blur

N_CHANNELS = 4
CLIP_SIGMAS = 10.0
CLIP_PASSES = 3


def fit_gain(shorts: list[np.ndarray], longs: list[np.ndarray]) -> float:
    """Least squares of short on long through the origin: k = sum l^2 / sum s l (PROTOCOL.md, Section 1; kept for the report)."""
    num = 0.0
    den = 0.0
    for s, l in zip(shorts, longs):
        m = (l >= GAIN_RANGE[0]) & (l <= GAIN_RANGE[1])
        num += float(np.sum(l[m] * l[m]))
        den += float(np.sum(s[m] * l[m]))
    return num / den


def fit_gain_offset(shorts: list[np.ndarray], longs: list[np.ndarray], planes: list[int]) -> tuple[float, np.ndarray]:
    """Joint least squares s_p = l_p / k + c_p over pixels with l <= 0.90 (PROTOCOL.md, deviation D2).

    `planes` gives the plane index of each (short, long) pair. Returns (k, offsets per plane).
    """
    n_planes = max(planes) + 1
    ata = np.zeros((n_planes + 1, n_planes + 1))
    atb = np.zeros(n_planes + 1)
    for s, l, p in zip(shorts, longs, planes):
        m = l <= GAIN_RANGE[1]
        lv, sv = l[m], s[m]
        ata[0, 0] += float(np.sum(lv * lv))
        ata[0, p + 1] += float(np.sum(lv))
        ata[p + 1, 0] += float(np.sum(lv))
        ata[p + 1, p + 1] += float(lv.size)
        atb[0] += float(np.sum(lv * sv))
        atb[p + 1] += float(np.sum(sv))
    sol = np.linalg.solve(ata, atb)
    return float(1.0 / sol[0]), sol[1:]


def binned_variance(s: np.ndarray, l: np.ndarray, k: float, keep: np.ndarray, bins: int = CALIB_BINS):
    """Quantile bins of mu = l/k over the kept pixels; variance of r = s - l/k per bin.

    The variance is the plain sample variance after an iterative clip of
    residuals farther than 10 standard deviations from the bin median
    (PROTOCOL.md, deviation D1: the MAD is biased for low photon counts).
    Returns arrays (mu_mean, variance, count).
    """
    mu = (l / k)[keep]
    r = (s - l / k)[keep]
    if mu.size < bins * 20:
        return np.empty(0), np.empty(0), np.empty(0)
    order = np.argsort(mu, kind="stable")
    mu, r = mu[order], r[order]
    out_mu, out_var, out_n = [], [], []
    for part_mu, part_r in zip(np.array_split(mu, bins), np.array_split(r, bins)):
        med = np.median(part_r)
        keep_bin = np.ones(part_r.size, dtype=bool)
        for _ in range(CLIP_PASSES):
            sd = float(np.std(part_r[keep_bin]))
            keep_bin = np.abs(part_r - med) <= CLIP_SIGMAS * sd
        out_mu.append(float(np.mean(part_mu[keep_bin])))
        out_var.append(float(np.var(part_r[keep_bin])))
        out_n.append(float(keep_bin.sum()))
    return np.array(out_mu), np.array(out_var), np.array(out_n, dtype=np.float64)


def calibration_bins(scene_data: list[dict], edge_masks: dict) -> list[dict]:
    """Bins for every scene and channel.

    scene_data: [{scene, iso, k, crops: [{crop_id, short (4,H,W), long (4,H,W)}]}]
    edge_masks: {crop_id: boolean (H, W) edge mask}
    """
    rows = []
    for sd in scene_data:
        for c in range(N_CHANNELS):
            s_all, l_all, keep_all = [], [], []
            for crop in sd["crops"]:
                l = crop["long"][c]
                keep = (l < CALIB_MAX_LONG) & ~edge_masks[crop["crop_id"]]
                s_all.append(crop["short"][c].ravel())
                l_all.append(l.ravel())
                keep_all.append(keep.ravel())
            mu, var, n = binned_variance(np.concatenate(s_all), np.concatenate(l_all), sd["k"], np.concatenate(keep_all))
            rows.append({"scene": sd["scene"], "iso": sd["iso"], "k": sd["k"], "channel": c, "mu": mu, "var": var, "n": n})
    return rows


def _design(iso: float, k: float, mu: np.ndarray) -> np.ndarray:
    """Columns for (alpha, beta0, beta1) of the residual variance model."""
    return np.column_stack([iso * mu * (1.0 + 1.0 / k), np.full_like(mu, 1.0 + 1.0 / k**2), np.full_like(mu, iso**2 * (1.0 + 1.0 / k**2))])


def fit_model(bins: list[dict], scenes: set | None = None) -> np.ndarray:
    """Weighted least squares with non-negative parameters; returns params[channel] = (alpha, beta0, beta1)."""
    params = np.zeros((N_CHANNELS, 3))
    for c in range(N_CHANNELS):
        xs, ys, ws = [], [], []
        for row in bins:
            if row["channel"] != c or (scenes is not None and row["scene"] not in scenes) or row["mu"].size == 0:
                continue
            ok = row["var"] > 0
            xs.append(_design(row["iso"], row["k"], row["mu"][ok]))
            ys.append(row["var"][ok])
            ws.append(row["n"][ok] / row["var"][ok] ** 2)
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        sw = np.sqrt(np.concatenate(ws))
        xw, yw = x * sw[:, None], y * sw
        scale = np.linalg.norm(xw, axis=0)
        scale[scale == 0] = 1.0
        xs_ = xw / scale
        best, best_sse = np.zeros(3), np.inf
        for size in range(1, 4):
            for subset in itertools.combinations(range(3), size):
                sol, *_ = np.linalg.lstsq(xs_[:, subset], yw, rcond=None)
                if np.any(sol < 0):
                    continue
                full = np.zeros(3)
                full[list(subset)] = sol / scale[list(subset)]
                sse = float(np.sum((xw @ full - yw) ** 2))
                if sse < best_sse - 1e-18:
                    best, best_sse = full, sse
        params[c] = best
    return params


def model_ab(params: np.ndarray, channel: int, iso: float) -> tuple[float, float]:
    """(a, b) of the short exposure for a channel and ISO."""
    alpha, beta0, beta1 = params[channel]
    return float(alpha * iso), float(beta0 + beta1 * iso**2)


def input_ab(params: np.ndarray, channel: int, iso: float, k: float) -> tuple[float, float]:
    """(a', b') of the gain-scaled input y = k * s."""
    a, b = model_ab(params, channel, iso)
    return k * a, k * k * b


def fit_quality(bins: list[dict], params: np.ndarray) -> dict:
    """Weighted R^2 of log variance and median absolute relative error, per channel."""
    out = {}
    for c in range(N_CHANNELS):
        pred_all, obs_all = [], []
        for row in bins:
            if row["channel"] != c or row["mu"].size == 0:
                continue
            ok = row["var"] > 0
            pred_all.append(_design(row["iso"], row["k"], row["mu"][ok]) @ params[c])
            obs_all.append(row["var"][ok])
        pred, obs = np.concatenate(pred_all), np.concatenate(obs_all)
        lp, lo = np.log(pred), np.log(obs)
        r2 = 1.0 - np.sum((lo - lp) ** 2) / np.sum((lo - lo.mean()) ** 2)
        out[c] = {"r2_log": float(r2), "median_abs_rel_error": float(np.median(np.abs(pred / obs - 1.0)))}
    return out


def standardized_residual(s: np.ndarray, l: np.ndarray, k: float, a: float, b: float) -> np.ndarray:
    mu = np.maximum(l / k, 0.0)
    var = a * mu * (1.0 + 1.0 / k) + b * (1.0 + 1.0 / k**2)
    return (s - l / k) / np.sqrt(var)


def noise_variance_map(y: np.ndarray, a_in: float, b_in: float) -> np.ndarray:
    """Per-pixel variance of the input estimated without the reference: a' max(g(y), 0) + b'."""
    return a_in * np.maximum(gaussian_blur(y, 1.0), 0.0) + b_in


def synthetic_short(mu: np.ndarray, a: float, b: float, generator: np.random.Generator) -> np.ndarray:
    """a * Poisson(mu / a) + N(0, b), with mu clipped at 0."""
    lam = np.maximum(mu, 0.0) / a
    return a * generator.poisson(lam) + generator.normal(0.0, np.sqrt(b), size=mu.shape)


def outlier_fraction(z: np.ndarray, keep: np.ndarray) -> float:
    return float(np.mean(np.abs(z[keep]) > OUTLIER_SIGMAS))


def synthetic_generator(*extra: int) -> np.random.Generator:
    return rng("synthetic_noise", *extra)
