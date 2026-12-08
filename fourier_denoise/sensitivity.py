"""Sensitivity analysis: the smallest effect each paired comparison of H1 to H4 could detect.

This analysis was added after the results were known. It is NOT part of the
pre-registered protocol and it is NOT "observed power": it does not use the
observed mean differences as the true effects. It asks, for each comparison,
how large a true mean difference (in dB) would have to be for the study's own
test to detect it with 80 % power, given the spread between scenes that the
study observed.

Design, fixed here:
- 12 scenes (the scene-level differences of each comparison in analysis.json);
- the exact two-sided Wilcoxon signed-rank test of the study (zeros dropped,
  average ranks for ties, exact enumeration of the 2^n sign patterns);
- the most stringent Holm step of the comparison's family: the test must give
  p <= alpha / m, with alpha = 0.05 two-sided and m the family size (3 for H1,
  5 for H2, 2 for H3, 5 for H4);
- simulation: the observed scene-level differences are centred on zero,
  resampled with replacement (12 scenes per draw), and shifted by a true
  effect delta; power is the share of draws in which the test rejects in the
  direction of delta. The same draws are used for every delta (common random
  numbers), and the smallest delta with power >= 0.80 is found by bisection;
- seed derived from the base seed: SeedSequence([BASE_SEED, 7, crc32(key)]);
  tag 7 is used only here;
- check: the paired t approximation
  delta = (t_{1 - alpha/(2m), n-1} + t_{0.80, n-1}) * SD / sqrt(n).

H4 has no pre-registered test (its criterion is the upper bound of the
bootstrap interval); its row reports the same calculation for a test of a
zero gap, as a measure of the study's resolution, and says so.
"""

from __future__ import annotations

import itertools
import math
import zlib
from pathlib import Path

import numpy as np

from . import config
from .stats import wilcoxon_exact
from .tables import read_json, write_json

SENSITIVITY_TAG = 7  # seed tag of this analysis only (the protocol's tags are 1 to 6)
POWER = 0.80
DRAWS = 4000
TOLERANCE_DB = 0.0005
CHUNK = 500

FAMILIES = {
    "H1": "Wiener (measured spectrum) minus each fixed cut, PSNR, VST domain, oracle",
    "H2": "PSNR(VST) minus PSNR(linear) for each Fourier filter, oracle",
    "H3": "edge-zone PSNR: non-local means or best wavelet minus best Fourier filter, VST, oracle",
    "H4": "PSNR(oracle) minus PSNR(SURE) for each Fourier filter, VST (no pre-registered test)",
}

_SIGNS: dict[int, np.ndarray] = {}


def _signs(n: int) -> np.ndarray:
    if n not in _SIGNS:
        _SIGNS[n] = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.float64)
    return _SIGNS[n]


def _average_ranks_rows(a: np.ndarray) -> np.ndarray:
    """Average ranks (1-based, ties shared) of every row of a 2-D array."""
    less = (a[:, :, None] > a[:, None, :]).sum(axis=2)
    equal = (a[:, :, None] == a[:, None, :]).sum(axis=2)
    return less + (equal + 1) / 2.0


def wilcoxon_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact two-sided Wilcoxon p and W+ - W- for every row of x (same rules as stats.wilcoxon_exact)."""
    rows, n = x.shape
    p = np.empty(rows)
    direction = np.empty(rows)
    has_zero = np.any(x == 0, axis=1)
    full = ~has_zero
    if np.any(full):
        d = x[full]
        ranks = _average_ranks_rows(np.abs(d))
        w_plus = (ranks * (d > 0)).sum(axis=1)
        total = ranks.sum(axis=1)
        w_minus = total - w_plus
        observed = np.minimum(w_plus, w_minus)
        signs = _signs(n)
        pf = np.empty(d.shape[0])
        for start in range(0, d.shape[0], CHUNK):
            null = ranks[start:start + CHUNK] @ signs.T
            obs = observed[start:start + CHUNK, None]
            tot = total[start:start + CHUNK, None]
            pf[start:start + CHUNK] = np.mean((null <= obs + 1e-9) | (null >= tot - obs - 1e-9), axis=1)
        p[full] = np.minimum(1.0, pf)
        direction[full] = w_plus - w_minus
    for i in np.flatnonzero(has_zero):
        w = wilcoxon_exact(x[i])
        p[i] = w["p"]
        direction[i] = w["w_plus"] - w["w_minus"]
    return p, direction


def power_at(centred: np.ndarray, picks: np.ndarray, delta: float, alpha_test: float) -> float:
    """Share of resampled draws (centred differences + delta) in which the test rejects with the sign of delta."""
    sample = centred[picks] + delta
    p, direction = wilcoxon_rows(sample)
    return float(np.mean((p <= alpha_test + 1e-12) & (direction > 0)))


def mde_wilcoxon(scene_diffs: list[float], alpha_test: float, key: str, draws: int | None = None) -> dict:
    draws = draws or DRAWS
    d = np.asarray(scene_diffs, dtype=np.float64)
    n = d.size
    centred = d - d.mean()
    gen = np.random.default_rng(np.random.SeedSequence([config.BASE_SEED, SENSITIVITY_TAG, zlib.crc32(key.encode("utf-8"))]))
    picks = gen.integers(0, n, size=(draws, n))
    sd = float(np.std(d, ddof=1))
    lo, hi = 0.0, max(4.0 * sd, 0.01)
    while power_at(centred, picks, hi, alpha_test) < POWER:
        hi *= 2.0
        if hi > 1e3:
            return {"mde_db": None, "power_at_mde": None, "draws": draws}
    while hi - lo > TOLERANCE_DB:
        mid = 0.5 * (lo + hi)
        if power_at(centred, picks, mid, alpha_test) >= POWER:
            hi = mid
        else:
            lo = mid
    return {"mde_db": hi, "power_at_mde": power_at(centred, picks, hi, alpha_test), "draws": draws}


# ---------------------------------------------------------------------------- Student t (for the check)
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: int) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


def t_quantile(q: float, df: int) -> float:
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mde_t(sd: float, n: int, alpha_test: float) -> float:
    return (t_quantile(1.0 - alpha_test / 2.0, n - 1) + t_quantile(POWER, n - 1)) * sd / math.sqrt(n)


# ---------------------------------------------------------------------------- the analysis
def _rows(an: dict) -> list[dict]:
    h = an["hypotheses"]
    bf = an["best_fourier"]
    L = config.METHOD_LABELS
    out = []
    for r in h["H1"]["tests"]:
        out.append(("H1", f"H1/{r['against']}", f"{L['wiener_measured']} minus {L[r['against']]}", r))
    for r in h["H2"]["tests"]:
        out.append(("H2", f"H2/{r['method']}", f"{L[r['method']]}: VST minus linear", r))
    for r in h["H3"]["tests"]:
        out.append(("H3", f"H3/{r['method']}", f"Edges: {L[r['method']]} minus {L[bf]}", r))
    for r in h["H4"]["tests"]:
        out.append(("H4", f"H4/{r['method']}", f"{L[r['method']]}: oracle minus SURE", r))
    family = {k: sum(1 for x in out if x[0] == k) for k in FAMILIES}
    rows = []
    for hyp, key, label, r in out:
        diffs = r["scene_means"]
        n = len(diffs)
        m = family[hyp]
        alpha_test = config.ALPHA / m
        sd = float(np.std(np.asarray(diffs, dtype=np.float64), ddof=1))
        w = mde_wilcoxon(diffs, alpha_test, f"sensitivity/{key}")
        t = mde_t(sd, n, alpha_test)
        observed = float(np.mean(diffs))
        rows.append({
            "hypothesis": hyp, "key": key, "comparison": label, "scenes": n, "family_size": m, "alpha_per_test": alpha_test,
            "sd_between_scenes_db": sd, "observed_mean_db": observed,
            "mde_wilcoxon_db": w["mde_db"], "power_at_mde": w["power_at_mde"], "mde_paired_t_db": t, "draws": w["draws"],
            "observed_below_mde": (abs(observed) < w["mde_db"]) if w["mde_db"] is not None else None,
            "pre_registered_test": hyp != "H4",
        })
    return rows


def sensitivity(an: dict) -> dict:
    rows = _rows(an)
    n = rows[0]["scenes"]
    return {
        "label": "Sensitivity analysis (minimum detectable effect). Added after the results; not pre-registered; not observed power.",
        "design": {
            "scenes": n, "power": POWER, "alpha_two_sided": config.ALPHA,
            "correction": "most stringent Holm step of each family: p <= alpha / m",
            "families": FAMILIES,
            "test": "exact two-sided Wilcoxon signed-rank test on scene-level differences (the study's test)",
            "simulation": "observed scene-level differences centred on zero, resampled with replacement, shifted by delta; common random numbers; bisection on delta",
            "draws": rows[0]["draws"], "tolerance_db": TOLERANCE_DB,
            "seed": f"SeedSequence([{config.BASE_SEED}, {SENSITIVITY_TAG}, crc32(key)])",
            "check": "paired t approximation (t_{1-alpha/(2m), n-1} + t_{0.80, n-1}) * SD / sqrt(n)",
            "h4_note": "H4 has no pre-registered test; its rows give the resolution of a test of a zero gap.",
        },
        "smallest_exact_p": 2.0 / 2 ** n,
        "smallest_exact_p_text": f"2/2^{n}",
        "comparisons": rows,
    }


def sensitivity_and_write(results: Path) -> dict:
    out = sensitivity(read_json(results / "analysis.json"))
    write_json(results / "sensitivity.json", out)
    return out
