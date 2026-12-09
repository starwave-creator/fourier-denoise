"""Exploratory checks computed from the published per-crop results (not pre-specified).

These analyses were added after the results were known, in answer to an
external review. They are NOT part of the pre-specified protocol, they change
no result, criterion or verdict, and they read only result files that already
exist (analysis.json, selections.json, data_preparation.json); the SID crops
are not needed. Three checks:

1. H4 spread: for each Fourier filter, the median and range over scenes of the
   scene-level gap PSNR(oracle) - PSNR(SURE), next to the mean; the share of
   the summed gap (mean over the five filters) that comes from the three
   scenes with the largest gap; and how often SURE chose the end of the grid
   with the least smoothing.
2. Grid edge: for each method and domain, the share of the 148 planes whose
   oracle parameter sits at the end of its grid with the most smoothing, or at
   the end with the least smoothing. A choice at the edge means the best value
   on the grid may not be the best value of the method.
3. Alignment robustness: the main paired comparisons recomputed on the crops
   whose phase-correlation peak is at least 0.1 (the crops whose measured
   shift is reliable), next to the same computation on all included crops.
   Scene means, the mean over scenes and the exact two-sided Wilcoxon test of
   the study (unadjusted); no bootstrap, so no new random draws.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config
from .stats import scene_means, wilcoxon_exact
from .tables import read_json, write_json

PEAK_MIN = 0.1
TOP_SCENES = 3
# Main parameter of each method (index in its grid tuple) and the end of its grid with the most smoothing.
MAIN_PARAM = {
    "ideal": (0, "min", "cut-off"), "butterworth": (0, "min", "cut-off"),
    "gaussian": (0, "max", "sigma"), "blur": (0, "max", "sigma"),
    "wiener_measured": (0, "max", "alpha"), "wiener_white": (0, "max", "alpha"),
    "median": (0, "max", "window"), "nlm": (2, "max", "h factor"),
    "wavelet_haar": (0, "max", "levels"), "wavelet_d4": (0, "max", "levels"),
}
LABEL = "Exploratory checks from the published per-crop results. Added after the results; not pre-specified; they change no verdict."


def _r(v, d=6):
    return None if v is None else float(round(float(v), d))


def h4_spread(an: dict, sel: dict) -> dict:
    tests = an["hypotheses"]["H4"]["tests"]
    scenes = sorted({c["scene"] for c in sel["crops"]})
    per_filter = {}
    for t in tests:
        v = np.asarray(t["scene_means"], dtype=np.float64)
        per_filter[t["method"]] = {"mean_db": _r(v.mean()), "median_db": _r(np.median(v)), "min_db": _r(v.min()), "max_db": _r(v.max())}
    mean_gap = np.mean([np.asarray(t["scene_means"], dtype=np.float64) for t in tests], axis=0)
    order = np.argsort(-mean_gap, kind="stable")
    top = [scenes[i] for i in order[:TOP_SCENES]]
    share = float(mean_gap[order[:TOP_SCENES]].sum() / mean_gap.sum()) if mean_gap.sum() > 0 else None
    # SURE choices at the least-smoothing end of the grid (no filtering, or nearly none).
    planes = sel["planes"]
    weak = {}
    for m in config.FOURIER_METHODS:
        idx, strong, _ = MAIN_PARAM[m]
        values = sorted({t[idx] for t in config.method_grid(m)})
        end = values[0] if strong == "max" else values[-1]
        chosen = [float(p.split("|")[idx]) for p in sel["selections"][f"vst/{m}/sure"]["params"]]
        hits = [i for i, v in enumerate(chosen) if abs(v - end) < 1e-12]
        weak[m] = {"value": end, "planes": len(hits), "of": len(chosen), "scenes": sorted({planes[i]["scene"] for i in hits})}
    return {
        "definition": "scene-level gap PSNR(oracle) - PSNR(SURE), VST domain, dB; median and range over the scenes",
        "per_filter": per_filter,
        "scene_gap_mean_over_filters_db": {s: _r(g) for s, g in zip(scenes, mean_gap)},
        "top_scenes": top,
        "top_scenes_share_of_summed_gap": _r(share),
        "sure_least_smoothing_end": weak,
    }


def grid_edge(sel: dict) -> dict:
    out = {}
    for d in config.DOMAINS:
        for m in config.ALL_METHODS:
            idx, strong, name = MAIN_PARAM[m]
            values = sorted({t[idx] for t in config.method_grid(m)})
            hi_end, lo_end = (values[-1], values[0]) if strong == "max" else (values[0], values[-1])
            chosen = [float(p.split("|")[idx]) for p in sel["selections"][f"{d}/{m}/oracle"]["params"]]
            n = len(chosen)
            out[f"{d}/{m}"] = {
                "parameter": name, "most_smoothing_value": hi_end, "least_smoothing_value": lo_end,
                "share_at_most_smoothing_end": _r(sum(abs(v - hi_end) < 1e-12 for v in chosen) / n),
                "share_at_least_smoothing_end": _r(sum(abs(v - lo_end) < 1e-12 for v in chosen) / n),
                "planes": n,
            }
    return {"definition": "share of planes whose oracle parameter sits at an end of the pre-specified grid", "methods": out}


def _scene_test(values: np.ndarray, scenes: list[str]) -> dict:
    order, means = scene_means(values, scenes)
    w = wilcoxon_exact(means)
    return {"mean_db": _r(means.mean()), "p": _r(w["p"], 10), "scenes": len(order), "crops": int(len(values))}


def alignment_robustness(an: dict, sel: dict, dp: dict) -> dict:
    crops = [c["crop"] for c in sel["crops"]]
    scenes = [c["scene"] for c in sel["crops"]]
    peak = {a["crop"]: a["peak"] for a in dp["alignment"]}
    keep = np.array([peak[c] >= PEAK_MIN for c in crops])
    s = sel["selections"]
    bf, bw = an["best_fourier"], an["best_wavelet"]

    def v(m, key="psnr", d="vst", rule="oracle"):
        return np.asarray(s[f"{d}/{m}/{rule}"][key], dtype=np.float64)

    noisy = np.asarray(sel["noisy"]["psnr"], dtype=np.float64)
    rows = []
    for m in (bf, "nlm", bw):
        rows.append(("gain", f"gain/{m}", f"{config.METHOD_LABELS[m]}: gain over the noisy input", v(m) - noisy))
    for m in ("ideal", "gaussian", "butterworth"):
        rows.append(("H1", f"H1/{m}", f"Wiener (measured) minus {config.METHOD_LABELS[m]}", v("wiener_measured") - v(m)))
    rows.append(("H3", "H3/nlm", f"Edges: non-local means minus {config.METHOD_LABELS[bf]}", v("nlm", "psnr_edge") - v(bf, "psnr_edge")))
    rows.append(("H3", f"H3/{bw}", f"Edges: {config.METHOD_LABELS[bw]} minus {config.METHOD_LABELS[bf]}", v(bw, "psnr_edge") - v(bf, "psnr_edge")))
    for m in config.FOURIER_METHODS:
        rows.append(("H4", f"H4/{m}", f"{config.METHOD_LABELS[m]}: oracle minus SURE", v(m) - v(m, rule="sure")))
    out = []
    for group, key, label, diff in rows:
        full = _scene_test(diff, scenes)
        sub = _scene_test(diff[keep], [sc for sc, k in zip(scenes, keep) if k])
        out.append({"group": group, "key": key, "comparison": label, "all_crops": full, "peak_at_least_0_1": sub})
    kept_scenes = sorted({sc for sc, k in zip(scenes, keep) if k})
    lost = sorted(set(scenes) - set(kept_scenes))
    return {
        "definition": f"included crops with phase-correlation peak >= {PEAK_MIN} against all included crops; scene means, mean over scenes, "
                      "exact two-sided Wilcoxon p (unadjusted)",
        "crops_all": len(crops), "crops_kept": int(keep.sum()), "scenes_kept": len(kept_scenes), "scenes_lost": lost,
        "included_crops_with_low_peak": sorted(c for c, k in zip(crops, keep) if not k),
        "comparisons": out,
    }


def exploratory(results: Path) -> dict:
    an = read_json(results / "analysis.json")
    sel = read_json(results / "selections.json")
    dp = read_json(results / "data_preparation.json")
    return {"label": LABEL, "h4_spread": h4_spread(an, sel), "grid_edge": grid_edge(sel),
            "alignment_robustness": alignment_robustness(an, sel, dp)}


def exploratory_and_write(results: Path) -> dict:
    out = exploratory(results)
    write_json(results / "exploratory.json", out)
    return out
