"""The study: data preparation, noise calibration and the full parameter sweep.

`prepare` loads the crops, fits the exposure gains, audits alignment,
builds the fixed zone masks, calibrates the noise model (all scenes and
leave-one-scene-out) and measures the noise spectral shape. `sweep_crop`
runs every method, parameter and domain on the four planes of one crop and
returns one metrics row per run. Nothing here reads a result before the
rules of PROTOCOL.md apply it.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import config
from .align import audit_crop
from .denoise import Domain, DomainPlane, sure_value
from .io import PLANES, load_crops
from .metrics import band_energy, sse_parts, ssim, zone_masks
from .noise import calibration_bins, fit_gain, fit_gain_offset, fit_model, fit_quality, input_ab, standardized_residual
from .spectra import masked_periodogram, normalize_shape


@dataclass
class CropData:
    index: int
    crop_id: str
    scene: str
    ratio: int
    iso: int
    k: float
    y: np.ndarray = field(repr=False)
    x: np.ndarray = field(repr=False)
    short: np.ndarray = field(repr=False)
    edge: np.ndarray = field(repr=False)
    flat: np.ndarray = field(repr=False)
    gradient: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    ssim_range: float = 1.0
    alignment: dict = field(default_factory=dict)


@dataclass
class Prepared:
    crops: list
    included: list
    scenes: list
    gains: dict
    bins: list
    params_all: np.ndarray
    params_loso: dict
    quality: dict
    shapes_loso: dict
    shape_all: dict


def prepare(data_dir: str) -> Prepared:
    raw = load_crops(data_dir)
    by_scene: dict[str, list] = {}
    for c in raw:
        by_scene.setdefault(c.scene, []).append(c)
    gains = {}
    for scene, items in sorted(by_scene.items()):
        shorts = [p for c in items for p in c.short]
        longs = [p for c in items for p in c.long]
        planes = [i for _ in items for i in range(len(PLANES))]
        k, offsets = fit_gain_offset(shorts, longs, planes)
        gains[scene] = {"k": k, "offsets": offsets, "k_through_origin": fit_gain(shorts, longs), "nominal": items[0].ratio}
    crops = []
    for i, c in enumerate(raw):
        k = gains[c.scene]["k"]
        short = c.short - gains[c.scene]["offsets"][:, None, None]
        y = k * short
        edge, flat, grad = zone_masks(c.long)
        valid = c.long < config.SATURATION
        crops.append(CropData(
            index=i, crop_id=c.crop_id, scene=c.scene, ratio=c.ratio, iso=c.iso, k=k, y=y, x=c.long, short=short,
            edge=edge, flat=flat, gradient=grad, valid=valid,
            ssim_range=float(np.percentile(c.long, config.SSIM_RANGE_PERCENTILE)),
            alignment=audit_crop(y, c.long),
        ))
    included = [c for c in crops if not c.alignment["excluded"]]
    scenes = sorted({c.scene for c in included})
    scene_data = []
    for scene in scenes:
        items = [c for c in included if c.scene == scene]
        scene_data.append({
            "scene": scene, "iso": items[0].iso, "k": items[0].k,
            "crops": [{"crop_id": c.crop_id, "short": c.short, "long": c.x} for c in items],
        })
    bins = calibration_bins(scene_data, {c.crop_id: c.edge for c in included})
    params_all = fit_model(bins)
    params_loso = {s: fit_model(bins, set(scenes) - {s}) for s in scenes}
    quality = fit_quality(bins, params_all)
    shapes_loso = {s: measured_shapes([c for c in included if c.scene != s], params_loso[s]) for s in scenes}
    shape_all = measured_shapes(included, params_all)
    return Prepared(crops, included, scenes, gains, bins, params_all, params_loso, quality, shapes_loso, shape_all)


def measured_shapes(crops: list, params: np.ndarray) -> dict:
    """Mean-1 spectral shape of the standardized residuals per channel, edges and saturated pixels masked out."""
    shapes = {}
    for ch in range(len(PLANES)):
        acc = None
        for c in crops:
            a, b = input_ab(params, ch, c.iso, 1.0)
            r = standardized_residual(c.short[ch], c.x[ch], c.k, a, b)
            w = (~c.edge & c.valid[ch]).astype(np.float64)
            p = masked_periodogram(np.where(w > 0, r, 0.0), w)
            acc = p if acc is None else acc + p
        shapes[ch] = normalize_shape(acc / len(crops))
    return shapes


# ---------------------------------------------------------------------- sweep

ROW_FIELDS = ("crop", "scene", "ratio", "iso", "channel", "domain", "method", "params", "kind",
              "sse", "n", "sse_edge", "n_edge", "sse_flat", "n_flat", "ssim",
              "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "sure")


def _metrics(est: np.ndarray, c: CropData, ch: int) -> list:
    x = c.x[ch]
    valid = c.valid[ch]
    parts = sse_parts(est, x, valid, c.edge, c.flat)
    s = ssim(est, x, c.ssim_range, valid)
    bands = band_energy(np.where(valid, est - x, 0.0))
    return list(parts) + [s] + list(bands)


def _fmt(params: tuple) -> str:
    return "|".join(f"{p:g}" for p in params)


def expected_rows_per_crop() -> int:
    """Rows written by `sweep_crop`: per channel, the noisy input plus, per domain, every grid point and 4 physical rows."""
    per_domain = sum(len(config.method_grid(m)) for m in config.ALL_METHODS) + 4
    return len(PLANES) * (1 + len(config.DOMAINS) * per_domain)


def sweep_crop(job: tuple, progress=None) -> list:
    """All runs of one crop. job = (CropData, params_loso_for_scene, shapes_for_scene).

    `progress(channel, domain, method)` is called after each method, if given.
    """
    c, params, shapes = job
    rows = []
    base = [c.crop_id, c.scene, c.ratio, c.iso]
    for ch in range(len(PLANES)):
        a_in, b_in = input_ab(params, ch, c.iso, c.k)
        rows.append(base + [ch, "none", "noisy", "", "grid"] + _metrics(c.y[ch], c, ch) + [np.nan])
        for d_index, dname in enumerate(config.DOMAINS):
            dom = Domain(dname, c.y[ch], a_in, b_in)
            plane = DomainPlane(dom.z, dom.sigma2, shapes[ch])
            eps = config.SURE_EPS * float(np.sqrt(dom.sigma2))
            probe = config.rng("sure_probe", c.index, ch, d_index).standard_normal(dom.z.shape)
            pert = DomainPlane(dom.z + eps * probe, dom.sigma2, shapes[ch])
            for method in config.ALL_METHODS:
                for prm, out in plane.run_all(method):
                    est = dom.inverse(out)
                    sure = np.nan
                    if method != "nlm":
                        sure = sure_value(dom.z, out, pert.run_one(method, prm), probe, eps, dom.var_map)
                    rows.append(base + [ch, dname, method, _fmt(prm), "grid"] + _metrics(est, c, ch) + [sure])
                if progress:
                    progress(ch, dname, method)
            phys = plane.physical_params()
            rows.append(base + [ch, dname, "physical_rho", _fmt((phys["rho"],)), "info"] + [np.nan] * 15 + [np.nan])
            for method in ("ideal", "gaussian", "butterworth"):
                est = dom.inverse(plane.run_one(method, phys[method]))
                rows.append(base + [ch, dname, method, _fmt(phys[method]), "physical"] + _metrics(est, c, ch) + [np.nan])
    return rows


def run_sweep(prep: Prepared, workers: int = 1, progress=None) -> list:
    jobs = [(c, prep.params_loso[c.scene], prep.shapes_loso[c.scene]) for c in prep.included]
    rows = []
    if workers <= 1:
        for i, job in enumerate(jobs):
            rows.extend(sweep_crop(job))
            if progress:
                progress(i + 1, len(jobs), job[0].crop_id)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (job, result) in enumerate(zip(jobs, pool.map(sweep_crop, jobs))):
                rows.extend(result)
                if progress:
                    progress(i + 1, len(jobs), job[0].crop_id)
    return rows
