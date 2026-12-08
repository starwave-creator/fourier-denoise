"""Noise results: calibration report, whiteness of the real noise (H5) and synthetic against real noise (comparison 8).

All residuals here use the calibration on all included scenes (PROTOCOL.md,
Section 3: the all-scene calibration is the one reported as a result).
"""

from __future__ import annotations

import numpy as np

from . import config
from .io import PLANES
from .noise import model_ab, outlier_fraction, standardized_residual, synthetic_generator, synthetic_short
from .spectra import axis_ratio, band_ratio_log2, flat_tile_spectrum, hann_periodogram, radial_mean
from .stats import compare, holm, ks_two_sample
from .analysis import tag


def calibration_report(prep) -> dict:
    """Fitted parameters, fit quality, binned variances and the predicted curves per channel."""
    params = prep.params_all
    channels = {}
    for ch, name in enumerate(PLANES):
        alpha, beta0, beta1 = params[ch]
        channels[name] = {
            "alpha": float(alpha), "beta0": float(beta0), "beta1": float(beta1),
            "r2_log": prep.quality[ch]["r2_log"], "median_abs_rel_error": prep.quality[ch]["median_abs_rel_error"],
        }
    bins = []
    for row in prep.bins:
        if row["mu"].size == 0:
            continue
        a, b = model_ab(params, row["channel"], row["iso"])
        k = row["k"]
        pred = a * row["mu"] * (1.0 + 1.0 / k) + b * (1.0 + 1.0 / k**2)
        bins.append({"scene": row["scene"], "iso": int(row["iso"]), "k": float(k), "channel": PLANES[row["channel"]],
                     "mu": row["mu"], "var": row["var"], "n": row["n"], "predicted": pred})
    loso = {s: {PLANES[ch]: [float(v) for v in prep.params_loso[s][ch]] for ch in range(len(PLANES))} for s in prep.scenes}
    # Exploratory (not pre-registered): per scene, the median ratio of observed to modelled bin variance over the four channels,
    # and the robust spread (half the 15.87-84.13 % range) of the standardized residuals in flat pixels.
    per_scene = {}
    for s in prep.scenes:
        ratios = [v / p for b in bins if b["scene"] == s for v, p in zip(b["var"], b["predicted"]) if p > 0]
        spreads = []
        for c in (c for c in prep.included if c.scene == s):
            for ch in range(len(PLANES)):
                r, _, _ = _residuals(prep, c, ch)
                q = np.quantile(r[c.flat & c.valid[ch]], [0.1587, 0.8413])
                spreads.append(float((q[1] - q[0]) / 2))
        first = next(c for c in prep.included if c.scene == s)
        per_scene[s] = {"iso": first.iso, "median_variance_ratio": float(np.median(ratios)), "max_variance_ratio": float(np.max(ratios)),
                        "robust_residual_sd": float(np.mean(spreads))}
    return {"model": "Var[s|mu] = a*mu + b, a = alpha*ISO, b = beta0 + beta1*ISO^2 (normalized short-exposure units)",
            "channels": channels, "bins": bins, "loso_params": loso,
            "per_scene_fit_exploratory": per_scene}


def _residuals(prep, crop, ch):
    a, b = model_ab(prep.params_all, ch, crop.iso)
    r = standardized_residual(crop.short[ch], crop.x[ch], crop.k, a, b)
    return r, a, b


def whiteness(prep) -> dict:
    """H5: low/high band power ratio of standardized residuals in flat tiles, per channel, and the extra reports."""
    crops = prep.included
    scenes = [c.scene for c in crops]
    per_channel = {}
    profiles = {}
    tests = []
    for ch, name in enumerate(PLANES):
        tile_stat, crop_stat, axes, outliers, tile_specs = [], [], [], [], []
        for c in crops:
            r, _, _ = _residuals(prep, c, ch)
            valid = c.valid[ch]
            spec = flat_tile_spectrum(r, c.gradient, valid)
            tile_stat.append(band_ratio_log2(spec) if spec is not None else np.nan)
            if spec is not None:
                tile_specs.append(spec)
            whole = hann_periodogram(np.where(valid, r, 0.0))
            crop_stat.append(band_ratio_log2(whole))
            axes.append(axis_ratio(whole))
            outliers.append(outlier_fraction(r, valid & ~c.edge))
        tile_stat = np.array(tile_stat)
        keep = np.isfinite(tile_stat)
        res = compare(tile_stat[keep], [s for s, k in zip(scenes, keep) if k], tag(f"H5/{name}"))
        res["channel"] = name
        res["excludes_zero"] = bool(res["low"] > 0 or res["high"] < 0)
        tests.append(res)
        per_channel[name] = {
            "whole_crop_log2_ratio": compare(np.array(crop_stat), scenes, tag(f"H5/whole/{name}")),
            "axis_power_ratio": compare(np.array(axes), scenes, tag(f"H5/axes/{name}")),
            "outlier_fraction": compare(np.array(outliers), scenes, tag(f"H5/outliers/{name}")),
            "crops_with_flat_tiles": int(keep.sum()),
        }
        centers, prof = radial_mean(np.mean(tile_specs, axis=0), bins=16)
        profiles[name] = {"rho": centers, "power": prof}
    _with_holm = holm([t["wilcoxon"]["p"] for t in tests])
    for t, p in zip(tests, _with_holm):
        t["p_holm"] = p
    n_ok = sum(t["excludes_zero"] for t in tests)
    verdict = "supported" if n_ok == len(tests) else ("partially supported" if n_ok else "not supported")
    # G1-G2 correlation of residuals at the same site (flat, valid pixels).
    corr = []
    for c in crops:
        r1, _, _ = _residuals(prep, c, 1)
        r2, _, _ = _residuals(prep, c, 3)
        m = c.flat & c.valid[1] & c.valid[3]
        corr.append(float(np.corrcoef(r1[m], r2[m])[0, 1]))
    return {
        "hypothesis": "H5", "verdict": verdict, "tests": tests, "per_channel": per_channel,
        "g1_g2_correlation": compare(np.array(corr), scenes, tag("H5/g1g2")),
        "radial_profiles": profiles,
        "statistic": "log2(P_low / P_high), low 0 < rho <= 0.125, high 0.375 <= rho <= 0.5; white noise gives 0",
    }


def synthetic_vs_real(prep) -> dict:
    """Comparison 8: KS distance between standardized real and synthetic residuals in flat pixels, and their spectra."""
    out = {}
    for ch, name in enumerate(PLANES):
        real_all, syn_all, real_ratio, syn_ratio = [], [], [], []
        scenes = []
        for c in prep.included:
            r, a, b = _residuals(prep, c, ch)
            mu = c.x[ch] / c.k
            s_syn = synthetic_short(mu, a, b, synthetic_generator(c.index, ch))
            r_syn = (s_syn - mu) / np.sqrt(a * np.maximum(mu, 0.0) + b)
            m = c.flat & c.valid[ch]
            real_all.append(r[m])
            syn_all.append(r_syn[m])
            spec_r = flat_tile_spectrum(r, c.gradient, c.valid[ch])
            spec_s = flat_tile_spectrum(r_syn, c.gradient, c.valid[ch])
            if spec_r is not None and spec_s is not None:
                real_ratio.append(band_ratio_log2(spec_r))
                syn_ratio.append(band_ratio_log2(spec_s))
                scenes.append(c.scene)
        ks = ks_two_sample(np.concatenate(real_all), np.concatenate(syn_all))
        ks["close"] = bool(ks["d"] < config.KS_CLOSE)
        diff = np.array(real_ratio) - np.array(syn_ratio)
        out[name] = {
            "ks": ks,
            "real_std": float(np.std(np.concatenate(real_all))),
            "synthetic_std": float(np.std(np.concatenate(syn_all))),
            "log2_ratio_real_minus_synthetic": compare(diff, scenes, tag(f"C8/{name}")),
            "log2_ratio_synthetic": compare(np.array(syn_ratio), scenes, tag(f"C8/syn/{name}")),
        }
    return out


def residual_spectrum_2d(prep, ch: int = 1) -> np.ndarray:
    """Mean flat-tile periodogram (32 x 32, DC in the corner) of the standardized residuals of one channel."""
    specs = []
    for c in prep.included:
        r, _, _ = _residuals(prep, c, ch)
        s = flat_tile_spectrum(r, c.gradient, c.valid[ch])
        if s is not None:
            specs.append(s)
    return np.mean(specs, axis=0)
