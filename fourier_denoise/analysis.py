"""From the sweep rows to selections, hypotheses (H1 to H5) and the secondary comparisons.

Every rule applied here is the one written in PROTOCOL.md (with its dated
deviations). The unit of analysis is the scene: crop-level differences go to
`stats.compare`, which averages them within scene, bootstraps the scenes and
runs the exact Wilcoxon test on the scene means.
"""

from __future__ import annotations

import zlib

import numpy as np

from . import config
from .io import PLANES
from .stats import compare, holm, spearman_permutation

# Metric columns of a run, in ROW_FIELDS order after "kind".
M_SSE, M_N, M_SSE_E, M_N_E, M_SSE_F, M_N_F, M_SSIM = range(7)
M_BANDS = slice(7, 15)
N_METRICS = 15


def tag(key: str) -> int:
    """Stable seed tag of a comparison, from its name."""
    return zlib.crc32(key.encode("utf-8"))


class Sweep:
    """Sweep rows reorganized as arrays indexed by plane (crop, channel) and grid point."""

    def __init__(self, rows: list, fields: tuple):
        col = {f: i for i, f in enumerate(fields)}
        metric_start = col["sse"]
        planes: dict[tuple, int] = {}
        self.plane_info: list[dict] = []
        for r in rows:
            key = (r[col["crop"]], int(r[col["channel"]]))
            if key not in planes:
                planes[key] = len(planes)
                self.plane_info.append({"crop": r[col["crop"]], "scene": r[col["scene"]], "ratio": int(r[col["ratio"]]),
                                        "iso": int(r[col["iso"]]), "channel": int(r[col["channel"]])})
        self.n_planes = len(planes)
        self.noisy = np.full((self.n_planes, N_METRICS), np.nan)
        grid_rows: dict[tuple, dict] = {}
        self.physical: dict[tuple, np.ndarray] = {}
        self.physical_params: dict[tuple, list] = {}
        self.physical_rho: dict[str, np.ndarray] = {d: np.full(self.n_planes, np.nan) for d in config.DOMAINS}
        for r in rows:
            p = planes[(r[col["crop"]], int(r[col["channel"]]))]
            method, domain, kind, prm = r[col["method"]], r[col["domain"]], r[col["kind"]], r[col["params"]]
            metrics = np.array(r[metric_start:metric_start + N_METRICS], dtype=np.float64)
            if method == "noisy":
                self.noisy[p] = metrics
            elif method == "physical_rho":
                self.physical_rho[domain][p] = float(prm)
            elif kind == "physical":
                key = (domain, method)
                self.physical.setdefault(key, np.full((self.n_planes, N_METRICS), np.nan))[p] = metrics
                self.physical_params.setdefault(key, [""] * self.n_planes)[p] = prm
            else:
                grid_rows.setdefault((domain, method), {}).setdefault(prm, {})[p] = (metrics, float(r[col["sure"]]))
        self.grid: dict[tuple, dict] = {}
        for key, by_param in grid_rows.items():
            params = [p for p in (self._fmt(t) for t in config.method_grid(key[1])) if p in by_param]
            m = np.full((self.n_planes, len(params), N_METRICS), np.nan)
            s = np.full((self.n_planes, len(params)), np.nan)
            for gi, prm in enumerate(params):
                for p, (metrics, sure) in by_param[prm].items():
                    m[p, gi] = metrics
                    s[p, gi] = sure
            self.grid[key] = {"params": params, "metrics": m, "sure": s}
        self.crops = sorted({pi["crop"] for pi in self.plane_info}, key=lambda c: min(i for i, pi in enumerate(self.plane_info) if pi["crop"] == c))
        self.crop_scene = {pi["crop"]: pi["scene"] for pi in self.plane_info}
        self.crop_iso = {pi["crop"]: pi["iso"] for pi in self.plane_info}
        self.crop_ratio = {pi["crop"]: pi["ratio"] for pi in self.plane_info}
        self.crop_planes = {c: [i for i, pi in enumerate(self.plane_info) if pi["crop"] == c] for c in self.crops}

    @staticmethod
    def _fmt(params: tuple) -> str:
        return "|".join(f"{p:g}" for p in params)

    # ------------------------------------------------------------------ selections
    def select(self, domain: str, method: str, rule: str):
        """(metrics (P, M), chosen parameter per plane) for a selection rule."""
        g = self.grid[(domain, method)]
        m = g["metrics"]
        idx = np.arange(self.n_planes)
        if rule == "oracle":
            choice = np.nanargmin(m[:, :, M_SSE] / m[:, :, M_N], axis=1)
        elif rule == "sure":
            choice = np.nanargmin(g["sure"], axis=1)
        elif rule == "loso":
            choice = self._loso_choice(domain, method)
        elif rule == "physical":
            if method in ("wiener_measured", "wiener_white"):
                choice = np.full(self.n_planes, g["params"].index("1"))
            else:
                key = (domain, method)
                return self.physical[key], list(self.physical_params[key])
        else:
            raise KeyError(rule)
        return m[idx, choice], [g["params"][c] for c in choice]

    def _loso_choice(self, domain: str, method: str) -> np.ndarray:
        m = self.grid[(domain, method)]["metrics"]
        crops = self.crops
        # Crop PSNR for every grid point (same parameter on the four planes).
        psnr = np.array([10.0 * np.log10(m[self.crop_planes[c], :, M_N].sum(axis=0) / m[self.crop_planes[c], :, M_SSE].sum(axis=0)) for c in crops])
        choice = np.zeros(self.n_planes, dtype=int)
        for scene in sorted(set(self.crop_scene.values())):
            train = [i for i, c in enumerate(crops) if self.crop_scene[c] != scene]
            best = int(np.argmax(psnr[train].mean(axis=0)))
            for c in crops:
                if self.crop_scene[c] == scene:
                    choice[self.crop_planes[c]] = best
        return choice

    # ------------------------------------------------------------------ crop-level metrics
    def crop_metrics(self, plane_metrics: np.ndarray) -> dict:
        out = {"psnr": [], "ssim": [], "psnr_edge": [], "psnr_flat": [], "bands": []}
        for c in self.crops:
            pm = plane_metrics[self.crop_planes[c]]
            nz = self.noisy[self.crop_planes[c]]
            out["psnr"].append(10 * np.log10(pm[:, M_N].sum() / pm[:, M_SSE].sum()))
            out["psnr_edge"].append(10 * np.log10(pm[:, M_N_E].sum() / pm[:, M_SSE_E].sum()))
            out["psnr_flat"].append(10 * np.log10(pm[:, M_N_F].sum() / pm[:, M_SSE_F].sum()))
            out["ssim"].append(pm[:, M_SSIM].mean())
            out["bands"].append(pm[:, M_BANDS].sum(axis=0) / nz[:, M_BANDS].sum(axis=0))
        return {k: np.array(v) for k, v in out.items()}

    def plane_psnr(self, plane_metrics: np.ndarray) -> np.ndarray:
        return 10 * np.log10(plane_metrics[:, M_N] / plane_metrics[:, M_SSE])

    @property
    def scenes_of_crops(self) -> list[str]:
        return [self.crop_scene[c] for c in self.crops]


def _cmp(sw: Sweep, diff: np.ndarray, key: str, crops_mask: np.ndarray | None = None) -> dict:
    scenes = sw.scenes_of_crops
    if crops_mask is not None:
        diff = diff[crops_mask]
        scenes = [s for s, keep in zip(scenes, crops_mask) if keep]
    out = compare(diff, scenes, tag(key))
    out["key"] = key
    return out


def _with_holm(results: list[dict]) -> list[dict]:
    adj = holm([r["wilcoxon"]["p"] for r in results])
    for r, a in zip(results, adj):
        r["p_holm"] = a
    return results


def analyze(sw: Sweep) -> dict:
    """All selections, hypotheses H1 to H4 and comparisons 1 to 7 (H5, 8 and 9 come from other modules)."""
    sel = {}
    for domain in config.DOMAINS:
        for method in config.ALL_METHODS:
            for rule in ("oracle", "sure", "loso", "physical"):
                if rule == "sure" and method == "nlm":
                    continue
                if rule == "physical" and method not in config.FOURIER_METHODS:
                    continue
                pm, params = sw.select(domain, method, rule)
                sel[(domain, method, rule)] = {"crop": sw.crop_metrics(pm), "plane_psnr": sw.plane_psnr(pm), "params": params}
    noisy = {"crop": sw.crop_metrics(sw.noisy), "plane_psnr": sw.plane_psnr(sw.noisy)}
    vo = lambda m: sel[("vst", m, "oracle")]["crop"]  # noqa: E731

    # Summary of every method (gain over the noisy input) in both domains, oracle.
    summary = []
    for domain in config.DOMAINS:
        for method in config.ALL_METHODS:
            c = sel[(domain, method, "oracle")]["crop"]
            gain = _cmp(sw, c["psnr"] - noisy["crop"]["psnr"], f"summary/{domain}/{method}")
            summary.append({
                "domain": domain, "method": method, "psnr_mean": float(np.mean(c["psnr"])), "ssim_mean": float(np.mean(c["ssim"])),
                "psnr_edge_mean": float(np.mean(c["psnr_edge"])), "psnr_flat_mean": float(np.mean(c["psnr_flat"])),
                "gain": gain, "bands": [float(v) for v in np.mean(c["bands"], axis=0)],
            })
    noisy_summary = {"psnr_mean": float(np.mean(noisy["crop"]["psnr"])), "ssim_mean": float(np.mean(noisy["crop"]["ssim"])),
                     "psnr_edge_mean": float(np.mean(noisy["crop"]["psnr_edge"])), "psnr_flat_mean": float(np.mean(noisy["crop"]["psnr_flat"]))}

    best_fourier = max(config.FOURIER_METHODS, key=lambda m: float(np.mean(vo(m)["psnr"])))
    best_wavelet = max(config.WAVELET_METHODS, key=lambda m: float(np.mean(vo(m)["psnr"])))

    # H1.
    h1 = _with_holm([_cmp(sw, vo("wiener_measured")["psnr"] - vo(m)["psnr"], f"H1/{m}") | {"against": m} for m in ("ideal", "gaussian", "butterworth")])
    h1_ok = [r["mean"] > 0 and r["p_holm"] < config.ALPHA for r in h1]
    h1_verdict = "supported" if all(h1_ok) else ("partially supported" if any(h1_ok) else "not supported")

    # H2.
    h2_rows = []
    deltas = []
    for m in config.FOURIER_METHODS:
        d = sel[("vst", m, "oracle")]["crop"]["psnr"] - sel[("linear", m, "oracle")]["crop"]["psnr"]
        deltas.append(d)
        h2_rows.append(_cmp(sw, d, f"H2/{m}") | {"method": m})
    _with_holm(h2_rows)
    mean_delta = np.mean(deltas, axis=0)
    scene_list = sorted(set(sw.scenes_of_crops))
    scene_delta = np.array([mean_delta[[s == sc for s in sw.scenes_of_crops]].mean() for sc in scene_list])
    scene_iso = np.array([next(sw.crop_iso[c] for c in sw.crops if sw.crop_scene[c] == sc) for sc in scene_list])
    trend = spearman_permutation(scene_iso, scene_delta, tag("H2/trend"))
    h2_ok = [r["mean"] > 0 and r["p_holm"] < config.ALPHA for r in h2_rows]
    if all(h2_ok) and trend["rho"] > 0 and trend["p_one_sided"] < config.ALPHA:
        h2_verdict = "supported"
    elif any(h2_ok):
        h2_verdict = "partially supported"
    else:
        h2_verdict = "not supported"
    h2_by_iso = {}
    for name in config.ISO_BINS:
        mask = np.array([config.iso_bin(sw.crop_iso[c]) == name for c in sw.crops])
        h2_by_iso[name] = _cmp(sw, mean_delta, f"H2/iso/{name}", mask)

    # H3.
    h3 = _with_holm([
        _cmp(sw, vo("nlm")["psnr_edge"] - vo(best_fourier)["psnr_edge"], "H3/nlm") | {"method": "nlm"},
        _cmp(sw, vo(best_wavelet)["psnr_edge"] - vo(best_fourier)["psnr_edge"], "H3/wavelet") | {"method": best_wavelet},
    ])
    h3_ok = [r["mean"] > 0 and r["p_holm"] < config.ALPHA for r in h3]
    h3_verdict = "supported" if all(h3_ok) else ("partially supported" if any(h3_ok) else "not supported")
    h3_flat = [_cmp(sw, vo(m)["psnr_flat"] - vo(best_fourier)["psnr_flat"], f"H3/flat/{m}") | {"method": m} for m in ("nlm", best_wavelet)]

    # H4.
    h4 = []
    for m in config.FOURIER_METHODS:
        gap = vo(m)["psnr"] - sel[("vst", m, "sure")]["crop"]["psnr"]
        r = _cmp(sw, gap, f"H4/{m}") | {"method": m}
        r["below_threshold"] = r["high"] < config.H4_MAX_GAP_DB
        h4.append(r)
    n_ok = sum(r["below_threshold"] for r in h4)
    h4_verdict = "supported" if n_ok == len(h4) else ("partially supported" if n_ok else "not supported")

    # Comparison 1: frequency against space.
    c1 = _with_holm([_cmp(sw, vo(best_fourier)["psnr"] - vo(m)["psnr"], f"C1/{m}") | {"against": m,
                     "ssim_diff": _cmp(sw, vo(best_fourier)["ssim"] - vo(m)["ssim"], f"C1/ssim/{m}")} for m in config.SPACE_METHODS])
    # Comparison 2: with and without the GAT, every method.
    c2 = _with_holm([_cmp(sw, vo(m)["psnr"] - sel[("linear", m, "oracle")]["crop"]["psnr"], f"C2/{m}") | {"method": m} for m in config.ALL_METHODS])
    # Comparison 3: measured against white noise spectrum (both domains).
    c3 = _with_holm([_cmp(sw, sel[(d, "wiener_measured", "oracle")]["crop"]["psnr"] - sel[(d, "wiener_white", "oracle")]["crop"]["psnr"], f"C3/{d}") | {"domain": d} for d in config.DOMAINS])
    # Comparison 4: each Fourier filter against the best wavelet.
    c4 = _with_holm([_cmp(sw, vo(m)["psnr"] - vo(best_wavelet)["psnr"], f"C4/{m}") | {"method": m} for m in config.FOURIER_METHODS])
    # Comparison 5: Gaussian low-pass against Gaussian blur at equal sigma (correctness control).
    c5 = []
    for d in config.DOMAINS:
        gf, gb = sw.grid[(d, "gaussian")], sw.grid[(d, "blur")]
        for gi, prm in enumerate(gf["params"]):
            pf = 10 * np.log10(gf["metrics"][:, gi, M_N] / gf["metrics"][:, gi, M_SSE])
            pb = 10 * np.log10(gb["metrics"][:, gi, M_N] / gb["metrics"][:, gi, M_SSE])
            c5.append({"domain": d, "sigma": float(prm), "max_abs_db": float(np.max(np.abs(pf - pb))), "mean_db": float(np.mean(pf - pb))})
    c5_pass = all(r["max_abs_db"] <= config.CONTROL_MAX_DB for r in c5 if r["sigma"] >= config.CONTROL_SIGMA_MIN)
    # Comparison 6: selection rules.
    c6 = []
    for d in config.DOMAINS:
        for m in config.ALL_METHODS:
            entry = {"domain": d, "method": m, "oracle_psnr": float(np.mean(sel[(d, m, "oracle")]["crop"]["psnr"]))}
            for rule in ("physical", "sure", "loso"):
                if (d, m, rule) not in sel:
                    continue
                gap = sel[(d, m, "oracle")]["crop"]["psnr"] - sel[(d, m, rule)]["crop"]["psnr"]
                entry[rule] = _cmp(sw, gap, f"C6/{d}/{m}/{rule}")
                entry[f"{rule}_psnr"] = float(np.mean(sel[(d, m, rule)]["crop"]["psnr"]))
            c6.append(entry)
    # Comparison 7: by exposure ratio, ISO range and channel (gain over the noisy input, VST oracle).
    c7 = {"ratio": {}, "iso": {}, "channel": {}}
    focus = (best_fourier, "nlm", best_wavelet)
    for m in focus:
        gain = vo(m)["psnr"] - noisy["crop"]["psnr"]
        for ratio in sorted(set(sw.crop_ratio.values())):
            mask = np.array([sw.crop_ratio[c] == ratio for c in sw.crops])
            c7["ratio"].setdefault(str(ratio), {})[m] = _cmp(sw, gain, f"C7/ratio/{ratio}/{m}", mask)
        for name in config.ISO_BINS:
            mask = np.array([config.iso_bin(sw.crop_iso[c]) == name for c in sw.crops])
            c7["iso"].setdefault(name, {})[m] = _cmp(sw, gain, f"C7/iso/{name}/{m}", mask)
        plane_gain = sel[("vst", m, "oracle")]["plane_psnr"] - noisy["plane_psnr"]
        for ch, name in enumerate(PLANES):
            idx = [i for i, pi in enumerate(sw.plane_info) if pi["channel"] == ch]
            crops_ch = [sw.plane_info[i]["crop"] for i in idx]
            c7["channel"].setdefault(name, {})[m] = compare(plane_gain[idx], [sw.crop_scene[c] for c in crops_ch], tag(f"C7/channel/{name}/{m}"))

    def verdict_block(name, verdict, rows):
        return {"hypothesis": name, "verdict": verdict, "tests": rows}

    return {
        "best_fourier": best_fourier,
        "best_wavelet": best_wavelet,
        "noisy": noisy_summary,
        "summary": summary,
        "hypotheses": {
            "H1": verdict_block("H1", h1_verdict, h1),
            "H2": verdict_block("H2", h2_verdict, h2_rows) | {"trend": trend, "scene_delta": [float(v) for v in scene_delta],
                                                            "scene_iso": [int(v) for v in scene_iso], "scenes": scene_list, "by_iso": h2_by_iso},
            "H3": verdict_block("H3", h3_verdict, h3) | {"flat_zone": h3_flat},
            "H4": verdict_block("H4", h4_verdict, h4),
        },
        "comparisons": {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": {"rows": c5, "passed": c5_pass}, "C6": c6, "C7": c7},
        "selections": sel,
        "noisy_crop": noisy,
    }
