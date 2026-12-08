"""Statistics with the scene as unit of analysis.

- Two-stage cluster bootstrap: scenes with replacement, then crops with
  replacement within each drawn scene; percentile intervals.
- Exact Wilcoxon signed-rank test on scene-level differences (zeros dropped,
  average ranks for ties, exact distribution by enumerating sign patterns).
- Holm step-down correction.
- Matched-pairs rank-biserial correlation.
- Spearman correlation with a permutation test.
- Two-sample Kolmogorov-Smirnov statistic with its asymptotic p-value.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from .config import BOOTSTRAP_RESAMPLES, PERMUTATIONS, rng


def scene_means(values: np.ndarray, scenes: list[str]) -> tuple[list[str], np.ndarray]:
    order = sorted(set(scenes))
    vals = np.asarray(values, dtype=np.float64)
    means = np.array([vals[[s == sc for s in scenes]].mean() for sc in order])
    return order, means


def cluster_bootstrap(values: np.ndarray, scenes: list[str], tag: int, resamples: int = BOOTSTRAP_RESAMPLES, level: float = 0.95) -> dict:
    """Mean of scene means and its two-stage bootstrap interval."""
    vals = np.asarray(values, dtype=np.float64)
    order = sorted(set(scenes))
    groups = [vals[[s == sc for s in scenes]] for sc in order]
    estimate = float(np.mean([g.mean() for g in groups]))
    gen = rng("bootstrap", tag)
    n = len(groups)
    sizes = np.array([g.size for g in groups])
    max_size = int(sizes.max())
    padded = np.zeros((n, max_size))
    for i, g in enumerate(groups):
        padded[i, : g.size] = g
    pick = gen.integers(0, n, size=(resamples, n))
    m = sizes[pick]
    idx = np.floor(gen.random((resamples, n, max_size)) * m[..., None]).astype(np.int64)
    drawn = padded[pick[..., None], idx]
    used = np.arange(max_size)[None, None, :] < m[..., None]
    means = (drawn * used).sum(axis=2) / m
    stats = means.mean(axis=1)
    lo, hi = np.quantile(stats, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": estimate, "low": float(lo), "high": float(hi), "scenes": n}


def _average_ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="stable")
    ranks = np.empty(a.size)
    sorted_a = a[order]
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def wilcoxon_exact(diffs: np.ndarray) -> dict:
    """Two-sided exact Wilcoxon signed-rank test; returns W+, W-, p and the rank-biserial correlation."""
    d = np.asarray(diffs, dtype=np.float64)
    d = d[d != 0]
    n = d.size
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "w_minus": 0.0, "p": 1.0, "rank_biserial": 0.0}
    ranks = _average_ranks(np.abs(d))
    w_plus = float(ranks[d > 0].sum())
    total = float(ranks.sum())
    w_minus = total - w_plus
    # Exact null distribution of W+ over all 2^n sign patterns (n is at most 12 here).
    signs = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.float64)
    null = signs @ ranks
    observed = min(w_plus, w_minus)
    p = float(np.mean((null <= observed + 1e-9) | (null >= total - observed - 1e-9)))
    return {"n": n, "w_plus": w_plus, "w_minus": w_minus, "p": min(1.0, p), "rank_biserial": (w_plus - w_minus) / total}


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[idx]))
        adjusted[idx] = running
    return [float(v) for v in adjusted]


def compare(values: np.ndarray, scenes: list[str], tag: int) -> dict:
    """Bootstrap interval of the mean difference and the exact Wilcoxon test on scene means."""
    _, means = scene_means(values, scenes)
    out = cluster_bootstrap(values, scenes, tag)
    out.update({"wilcoxon": wilcoxon_exact(means), "scene_means": [float(v) for v in means]})
    return out


def spearman_permutation(x: np.ndarray, y: np.ndarray, tag: int, permutations: int = PERMUTATIONS) -> dict:
    """Spearman rho and one-sided (rho > 0) permutation p-value."""
    rx = _average_ranks(np.asarray(x, dtype=np.float64))
    ry = _average_ranks(np.asarray(y, dtype=np.float64))

    def corr(a, b):
        a = a - a.mean()
        b = b - b.mean()
        den = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
        return float(np.sum(a * b) / den) if den > 0 else 0.0

    rho = corr(rx, ry)
    gen = rng("permutation", tag)
    count = 0
    for _ in range(permutations):
        if corr(rx, gen.permutation(ry)) >= rho - 1e-12:
            count += 1
    return {"rho": rho, "p_one_sided": (count + 1) / (permutations + 1)}


def ks_two_sample(a: np.ndarray, b: np.ndarray) -> dict:
    """Two-sample KS statistic D and asymptotic p-value (Kolmogorov distribution)."""
    a = np.sort(np.asarray(a, dtype=np.float64))
    b = np.sort(np.asarray(b, dtype=np.float64))
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / a.size
    cdf_b = np.searchsorted(b, allv, side="right") / b.size
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    ne = a.size * b.size / (a.size + b.size)
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    p = 0.0
    for j in range(1, 101):
        p += 2 * (-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam)
    return {"d": d, "p": float(min(max(p, 0.0), 1.0)), "n_a": int(a.size), "n_b": int(b.size)}
