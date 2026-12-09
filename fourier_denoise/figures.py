"""Figures of the study, written as SVG (and small grayscale PNG images) from the result files.

Every plotted number is read from results/*.json, except the example images
and the example spectra, which are computed here from the data and saved
with their numbers in results/figure_data.json.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import config
from .analysis import tag
from .denoise import Domain, DomainPlane
from .filters_freq import radial_profile
from .io import PLANES
from .noise import input_ab
from .stats import cluster_bootstrap
from .svg import INK, INK_2, SEQ, SERIES, Panel, Svg, legend, png_gray
from .synthetic import poisson_gaussian, scene
from .tables import read_json, text_bytes, write_json
from .vst import gat_forward

LABEL = config.METHOD_LABELS
ISO_COLORS = {"low": SERIES[0], "medium": SERIES[1], "high": SERIES[2]}
ISO_NAMES = {"low": "ISO <= 500", "medium": "ISO 800 to 2000", "high": "ISO >= 4000"}
FAMILY_COLOR = {**{m: SERIES[0] for m in config.FOURIER_METHODS}, **{m: SERIES[1] for m in config.SPACE_METHODS},
                **{m: SERIES[2] for m in config.WAVELET_METHODS}}
# Figures whose content depends on the machine (timing): left out of the SHA-256 check.
MACHINE_DEPENDENT = ("figures/fig_quality_cost.svg",)


def _save(svg: Svg, path: Path) -> None:
    path.write_bytes(text_bytes(svg.to_string()))


# ---------------------------------------------------------------------------- 1. noise transfer
def fig_noise_transfer(cal: dict, out: Path) -> None:
    svg = Svg(520, 400, "Noise variance against signal level, per channel and ISO range",
              "Binned residual variance (dots) and the fitted Poisson-Gaussian model (lines) for the four Bayer channels.")
    bins = cal["bins"]
    mus = [m for b in bins for m in b["mu"] if m > 0]
    vs = [v for b in bins for v in b["var"] if v > 0]
    xlim = (10 ** math.floor(math.log10(min(mus))), 10 ** math.ceil(math.log10(max(mus))))
    ylim = (10 ** math.floor(math.log10(min(vs))), 10 ** math.ceil(math.log10(max(vs))))
    for i, ch in enumerate(PLANES):
        px, py = 60 + (i % 2) * 235, 20 + (i // 2) * 170
        p = Panel(svg, px, py, 190, 125, xlim, ylim, xlog=True, ylog=True)
        p.axes("clean signal mu (normalized)" if i >= 2 else "", "variance" if i % 2 == 0 else "", size=7.5)
        svg.text(px + 4, py + 10, ch, 8.5, weight="bold")
        for b in (b for b in bins if b["channel"] == ch):
            color = ISO_COLORS.get(config.iso_bin(b["iso"]), INK_2)
            pts = [(p.X(m), p.Y(v)) for m, v in zip(b["mu"], b["var"]) if m > 0 and v > 0]
            for x, y in pts:
                svg.circle(x, y, 1.6, color, None)
            line = [(p.X(m), p.Y(v)) for m, v in zip(b["mu"], b["predicted"]) if m > 0 and v > 0]
            svg.polyline(line, color, 1.0)
    legend(svg, 60, 392, [(ISO_NAMES[k], ISO_COLORS[k], None) for k in ISO_COLORS], 8, "dot", columns=3, col_width=140)
    _save(svg, out / "fig_noise_transfer.svg")


# ---------------------------------------------------------------------------- 2. radial spectrum
def example_crop(prep):
    """The first included crop of the highest-ISO scene (fixed rule)."""
    top = max(c.iso for c in prep.included)
    return next(c for c in prep.included if c.iso == top)


def spectrum_data(prep) -> dict:
    c = example_crop(prep)
    ch = 1
    a_in, b_in = input_ab(prep.params_loso[c.scene], ch, c.iso, c.k)
    dom = Domain("vst", c.y[ch], a_in, b_in)
    plane = DomainPlane(dom.z, dom.sigma2, prep.shapes_loso[c.scene][ch])
    with np.errstate(invalid="ignore", divide="ignore"):
        whitened = np.where(plane.mfac > 0, plane.spec.periodogram() / plane.mfac, np.nan)
    ok = np.isfinite(whitened)
    centers, p_in = radial_profile(np.where(ok, whitened, 0.0), plane.spec.rho, config.PHYSICAL_BINS, weights=ok.astype(float))
    ref = DomainPlane(gat_forward(c.x[ch], a_in, b_in), 1.0, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        wref = np.where(ref.mfac > 0, ref.spec.periodogram() / ref.mfac, np.nan)
    _, p_ref = radial_profile(np.where(ok, wref, 0.0), plane.spec.rho, config.PHYSICAL_BINS, weights=ok.astype(float))
    return {"crop": c.crop_id, "scene": c.scene, "iso": c.iso, "channel": "G1", "rho": centers, "input_power": p_in,
            "reference_power": p_ref, "noise_power": 1.0, "rho_physical": plane.physical_rho()}


def fig_radial_spectrum(sd: dict, out: Path) -> None:
    svg = Svg(360, 250, "Radial power spectrum of the input, the reference and the noise, with the physical cut",
              f"Example crop {sd['crop']} (ISO {sd['iso']}, G1 plane, VST domain). The physical cut is at rho = {sd['rho_physical']:.3f}.")
    vals = [v for v in sd["input_power"] + sd["reference_power"] if v and v > 0]
    ylim = (10 ** math.floor(math.log10(min(vals + [0.5]))), 10 ** math.ceil(math.log10(max(vals))))
    p = Panel(svg, 50, 15, 290, 180, (0, 0.5), ylim, ylog=True)
    p.axes("radial frequency rho (cycles per plane pixel)", "power (noise = 1)")
    svg.polyline([(p.X(r), p.Y(v)) for r, v in zip(sd["rho"], sd["input_power"]) if v and v > 0], SERIES[0])
    svg.polyline([(p.X(r), p.Y(v)) for r, v in zip(sd["rho"], sd["reference_power"]) if v and v > 0], SERIES[1])
    svg.line(p.X(0), p.Y(1.0), p.X(0.5), p.Y(1.0), INK_2, 1.2, "4 3")
    svg.line(p.X(sd["rho_physical"]), p.y0, p.X(sd["rho_physical"]), p.y0 + p.h, INK, 1.0, "2 2")
    svg.text(p.X(sd["rho_physical"]) + 3, p.y0 + 10, f"physical cut {sd['rho_physical']:.3f}", 7.5)
    legend(svg, 50, 240, [("noisy input", SERIES[0], None), ("reference (no noise)", SERIES[1], None), ("noise level", INK_2, "4 3")], 8, columns=3, col_width=100)
    _save(svg, out / "fig_radial_spectrum.svg")


# ---------------------------------------------------------------------------- 3. 2-D residual spectrum
def fig_residual_2d(spec: list, out: Path) -> None:
    s = np.fft.fftshift(np.array(spec, dtype=float))
    n = s.shape[0]
    logs = np.log2(s / np.mean(s))
    lim = max(0.5, float(np.ceil(np.max(np.abs(logs)) * 2) / 2))
    svg = Svg(330, 270, "Mean power spectrum of standardized noise residuals, G1 channel, flat 32 x 32 tiles",
              "Two-dimensional periodogram with zero frequency at the centre, in log2 units relative to the mean; white noise would be uniform.")
    cell = 6.5
    x0, y0 = 30, 15
    # Diverging around 0 would need two hues; the quantity is a magnitude ratio, so a single-hue ramp over |log2| is used with the sign in the legend.
    neg = ("#efefef", "#f9c9b0", "#f4a275", "#f47230")
    for i in range(n):
        for j in range(n):
            v = logs[i, j]
            t = min(abs(v) / lim, 0.999)
            ramp = SEQ if v >= 0 else neg
            color = ramp[int(t * len(ramp))] if v >= 0 else ramp[int(t * len(ramp))]
            svg.rect(x0 + j * cell, y0 + i * cell, cell, cell, color)
    svg.text(x0 + n * cell / 2, y0 + n * cell + 14, "horizontal frequency (-0.5 to 0.5)", 8, "middle", INK_2)
    svg.text(x0 - 8, y0 + n * cell / 2, "vertical frequency", 8, "middle", INK_2, rotate=-90)
    lx = x0 + n * cell + 12
    svg.text(lx, y0 + 8, "log2 power", 8)
    for k, color in enumerate(reversed(SEQ)):
        svg.rect(lx, y0 + 14 + k * 9, 10, 9, color)
    for k, color in enumerate(neg):
        svg.rect(lx, y0 + 14 + (len(SEQ) + k) * 9, 10, 9, color)
    svg.text(lx + 13, y0 + 21, f"+{lim:g}", 7.5, color=INK_2)
    svg.text(lx + 13, y0 + 14 + len(SEQ) * 9 + 3, "0", 7.5, color=INK_2)
    svg.text(lx + 13, y0 + 14 + (len(SEQ) + len(neg)) * 9, f"-{lim:g}", 7.5, color=INK_2)
    _save(svg, out / "fig_residual_spectrum_2d.svg")


# ---------------------------------------------------------------------------- 4. visual comparison (real crop, report only)
VISUAL_METHODS = ("noisy", "wiener_measured", "gaussian", "nlm", "wavelet_d4", "reference")


def visual_data(prep, bundle: dict, out: Path) -> dict:
    """PSNR of the mean of the four planes of the example crop for each method at its oracle parameters (VST).

    Earlier versions also wrote these images as figures/visual_<method>.png. They are derived from SID data, which are
    not redistributed (DATA.md), so they are no longer written; the entries keep their former "file" names so that
    figure_data.json stays byte for byte the published one.
    """
    c = example_crop(prep)
    sw = bundle["sweep"]
    planes = sw.crop_planes[c.crop_id]
    imgs = {}
    for method in VISUAL_METHODS:
        if method == "noisy":
            imgs[method] = c.y.mean(axis=0)
            continue
        if method == "reference":
            imgs[method] = c.x.mean(axis=0)
            continue
        params = bundle["selections"][("vst", method, "oracle")]["params"]
        est = []
        for ch in range(len(PLANES)):
            a_in, b_in = input_ab(prep.params_loso[c.scene], ch, c.iso, c.k)
            dom = Domain("vst", c.y[ch], a_in, b_in)
            plane = DomainPlane(dom.z, dom.sigma2, prep.shapes_loso[c.scene][ch])
            prm = tuple(float(v) for v in params[planes[ch]].split("|"))
            est.append(dom.inverse(plane.run_one(method, prm)))
        imgs[method] = np.mean(est, axis=0)
    white = float(np.percentile(imgs["reference"], 99.5))
    info = {"crop": c.crop_id, "scene": c.scene, "iso": c.iso, "ratio": c.ratio, "display": "clip(v / white, 0, 1)^(1/2.2), same white for all panels",
            "white": white, "panels": []}
    for method, img in imgs.items():
        mse = float(np.mean((img - imgs["reference"]) ** 2)) if method != "reference" else 0.0
        info["panels"].append({"method": method, "file": f"figures/visual_{method}.png",
                               "psnr_mean_plane_db": (10 * math.log10(1 / mse)) if mse > 0 else None})
    return info


# ---------------------------------------------------------------------------- 5. PSNR and SSIM with intervals
def ssim_intervals(sel: dict) -> dict:
    scenes = [c["scene"] for c in sel["crops"]]
    out = {}
    for m in config.ALL_METHODS:
        out[m] = cluster_bootstrap(np.array(sel["selections"][f"vst/{m}/oracle"]["ssim"]), scenes, tag(f"fig/ssim/{m}"))
    out["noisy"] = cluster_bootstrap(np.array(sel["noisy"]["ssim"]), scenes, tag("fig/ssim/noisy"))
    return out


def fig_psnr_ssim(an: dict, ssim_ci: dict, out: Path) -> None:
    rows = sorted((r for r in an["summary"] if r["domain"] == "vst"), key=lambda r: r["gain"]["mean"])
    n = len(rows)
    svg = Svg(520, 40 + 18 * n + 40, "PSNR gain and SSIM per method, VST domain, oracle parameter",
              "Dots are means over scenes; bars are 95 % two-stage bootstrap intervals.")
    lo = min(r["gain"]["low"] for r in rows)
    hi = max(r["gain"]["high"] for r in rows)
    pa = Panel(svg, 150, 20, 160, 18 * n, (math.floor(min(lo, 0)), math.ceil(hi)), (0, n))
    pa.axes("PSNR gain over the noisy input (dB)", "", yticks=[], size=7.5)
    ss = [ssim_ci[r["method"]] for r in rows] + [ssim_ci["noisy"]]
    pb = Panel(svg, 340, 20, 160, 18 * n, (round(min(s["low"] for s in ss) - 0.02, 2), round(min(1.0, max(s["high"] for s in ss) + 0.02), 2)), (0, n))
    pb.axes("SSIM (noisy input: dashed)", "", yticks=[], nx=4, size=7.5)
    svg.line(pb.X(ssim_ci["noisy"]["mean"]), pb.y0, pb.X(ssim_ci["noisy"]["mean"]), pb.y0 + pb.h, INK_2, 1, "3 3")
    for i, r in enumerate(rows):
        y = pa.Y(i + 0.5)
        col = FAMILY_COLOR[r["method"]]
        svg.text(145, y + 3, LABEL[r["method"]], 8, "end")
        svg.line(pa.X(r["gain"]["low"]), y, pa.X(r["gain"]["high"]), y, col, 1.5)
        svg.circle(pa.X(r["gain"]["mean"]), y, 3.5, col)
        s = ssim_ci[r["method"]]
        svg.line(pb.X(s["low"]), y, pb.X(s["high"]), y, col, 1.5)
        svg.circle(pb.X(s["mean"]), y, 3.5, col)
    legend(svg, 150, 40 + 18 * n + 30, [("Fourier filters", SERIES[0], None), ("spatial filters", SERIES[1], None), ("wavelets", SERIES[2], None)], 8, "dot", 3, 120)
    _save(svg, out / "fig_psnr_ssim.svg")


# ---------------------------------------------------------------------------- 6. error per band
def fig_band_error(an: dict, out: Path) -> None:
    edges = list(config.BAND_EDGES)
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(len(edges) - 1)]
    show = [an["best_fourier"], "wiener_measured", "blur", "nlm", an["best_wavelet"]]
    show = list(dict.fromkeys(show))
    rows = {r["method"]: r for r in an["summary"] if r["domain"] == "vst"}
    vals = [v for m in show for v in rows[m]["bands"] if v > 0]
    svg = Svg(360, 260, "Error energy per radial frequency band relative to the noisy input",
              "Values below 1 mean the method removed error in that band; VST domain, oracle parameter, mean over crops.")
    p = Panel(svg, 50, 15, 290, 175, (0, 0.5), (10 ** math.floor(math.log10(min(vals))), max(2.0, 10 ** math.ceil(math.log10(max(vals))))), ylog=True)
    p.axes("band centre rho (last band includes the corners)", "error energy / input")
    svg.line(p.X(0), p.Y(1), p.X(0.5), p.Y(1), INK_2, 1, "4 3")
    for i, m in enumerate(show):
        svg.polyline([(p.X(c), p.Y(v)) for c, v in zip(centers, rows[m]["bands"])], SERIES[i])
        for c, v in zip(centers, rows[m]["bands"]):
            svg.circle(p.X(c), p.Y(v), 2.5, SERIES[i])
    legend(svg, 50, 228, [(LABEL[m], SERIES[i], None) for i, m in enumerate(show)], 8, columns=3, col_width=105)
    _save(svg, out / "fig_band_error.svg")


# ---------------------------------------------------------------------------- 7. quality against cost
def fig_quality_cost(an: dict, timing: dict, out: Path) -> None:
    t = {r["method"]: r["median_seconds"] for r in timing["methods"]}
    rows = [r for r in an["summary"] if r["domain"] == "vst"]
    svg = Svg(360, 250, "Quality against compute cost",
              "PSNR gain (VST, oracle) against the median time for one 256 x 256 plane, logarithmic time axis. Times depend on the machine.")
    tmin, tmax = min(t.values()), max(t.values())
    g = [r["gain"]["mean"] for r in rows]
    p = Panel(svg, 50, 15, 290, 185, (10 ** math.floor(math.log10(tmin)), 10 ** math.ceil(math.log10(tmax))), (math.floor(min(g)) - 0.5, math.ceil(max(g)) + 0.5), xlog=True)
    p.axes("median time per plane (s)", "PSNR gain (dB)")
    for r in rows:
        x, y = p.X(t[r["method"]]), p.Y(r["gain"]["mean"])
        svg.circle(x, y, 4, FAMILY_COLOR[r["method"]])
        svg.text(x + 6, y + 3, LABEL[r["method"]], 7)
    legend(svg, 50, 240, [("Fourier filters", SERIES[0], None), ("spatial filters", SERIES[1], None), ("wavelets", SERIES[2], None)], 8, "dot", 3, 100)
    _save(svg, out / "fig_quality_cost.svg")


# ---------------------------------------------------------------------------- 8. oracle against SURE
def fig_oracle_sure(sel: dict, out: Path) -> None:
    svg = Svg(360, 290, "Crop PSNR with the SURE-selected parameter against the oracle, Fourier filters, VST domain",
              "Each dot is a crop; points on the diagonal mean SURE found the oracle setting.")
    allv = []
    for m in config.FOURIER_METHODS:
        allv += sel["selections"][f"vst/{m}/oracle"]["psnr"] + sel["selections"][f"vst/{m}/sure"]["psnr"]
    lim = (math.floor(min(allv)), math.ceil(max(allv)))
    p = Panel(svg, 50, 15, 220, 220, lim, lim)
    p.axes("PSNR, oracle (dB)", "PSNR, SURE (dB)")
    svg.line(p.X(lim[0]), p.Y(lim[0]), p.X(lim[1]), p.Y(lim[1]), INK_2, 1, "4 3")
    for i, m in enumerate(config.FOURIER_METHODS):
        o = sel["selections"][f"vst/{m}/oracle"]["psnr"]
        s = sel["selections"][f"vst/{m}/sure"]["psnr"]
        for a, b in zip(o, s):
            svg.circle(p.X(a), p.Y(b), 2.6, SERIES[i], "#ffffff", 0.6)
    legend(svg, 280, 30, [(LABEL[m], SERIES[i], None) for i, m in enumerate(config.FOURIER_METHODS)], 7.5, "dot")
    _save(svg, out / "fig_oracle_sure.svg")


# ---------------------------------------------------------------------------- 9. VST gain against ISO (H2)
def fig_vst_gain_iso(an: dict, out: Path) -> None:
    h2 = an["hypotheses"]["H2"]
    iso, gain = h2["scene_iso"], h2["scene_delta"]
    svg = Svg(360, 230, "Gain of the VST over the linear domain per scene against ISO, mean of the five Fourier filters",
              f"Spearman rho = {h2['trend']['rho']:.2f}, one-sided permutation p = {h2['trend']['p_one_sided']:.3f}.")
    lo, hi = min(gain + [0]), max(gain + [0])
    pad = 0.1 * (hi - lo or 1)
    p = Panel(svg, 50, 15, 290, 170, (100, 30000), (lo - pad, hi + pad), xlog=True)
    p.axes("ISO", "PSNR(VST) - PSNR(linear) (dB)", xticks=[100, 1000, 10000])
    svg.line(p.X(100), p.Y(0), p.X(30000), p.Y(0), INK_2, 1, "4 3")
    for x, y in zip(iso, gain):
        svg.circle(p.X(x), p.Y(y), 4, SERIES[0])
    svg.text(50, 222, f"Spearman rho = {h2['trend']['rho']:.2f}; one-sided permutation p = {h2['trend']['p_one_sided']:.3f}", 8, color=INK_2)
    _save(svg, out / "fig_vst_gain_iso.svg")


# ---------------------------------------------------------------------------- synthetic scene (web and report)
def synthetic_data(out: Path) -> dict:
    """Synthetic scene with Poisson-Gaussian noise denoised by a few methods (oracle on the known clean image)."""
    clean = scene(256) * 0.05  # dark scene: peak 0.031 of the white level
    a, b = 2.0e-4, 4.0e-7
    noisy = poisson_gaussian(clean, a, b)
    dom = Domain("vst", noisy, a, b)
    plane = DomainPlane(dom.z, dom.sigma2, None)
    res = {"a": a, "b": b, "peak": float(clean.max()), "methods": {}}
    outputs = {"clean": clean, "noisy": noisy}
    mse0 = float(np.mean((noisy - clean) ** 2))
    res["noisy_psnr_db"] = 10 * math.log10(float(clean.max()) ** 2 / mse0)
    for method in ("ideal", "gaussian", "wiener_white", "nlm", "wavelet_d4"):
        best = None
        for prm, z in plane.run_all(method):
            est = dom.inverse(z)
            mse = float(np.mean((est - clean) ** 2))
            if best is None or mse < best[0]:
                best = (mse, prm, est)
        outputs[method] = best[2]
        res["methods"][method] = {"params": "|".join(f"{v:g}" for v in best[1]),
                                  "psnr_db": 10 * math.log10(float(clean.max()) ** 2 / best[0])}
    white = float(clean.max())
    for name, img in outputs.items():
        png_gray(np.clip(img / white, 0, 1) ** (1 / 2.2), out / f"synthetic_{name}.png")
    res["files"] = {k: f"figures/synthetic_{k}.png" for k in outputs}
    res["note"] = "PSNR with the peak of the clean scene; oracle parameter on the known clean image; display gamma 1/2.2."
    return res


def build_all(prep, bundle: dict, results: Path) -> None:
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    cal = read_json(results / "noise_calibration.json")
    an = read_json(results / "analysis.json")
    sel = read_json(results / "selections.json")
    noise = read_json(results / "noise_results.json")
    timing = read_json(results / "timing.json")
    sd = spectrum_data(prep)
    ssim_ci = ssim_intervals(sel)
    data = {"spectrum_example": sd, "ssim_intervals": ssim_ci, "visual": visual_data(prep, bundle, out), "synthetic": synthetic_data(out)}
    write_json(results / "figure_data.json", data)
    data = read_json(results / "figure_data.json")
    fig_noise_transfer(cal, out)
    fig_radial_spectrum(data["spectrum_example"], out)
    fig_residual_2d(noise["residual_spectrum_2d_G1"], out)
    fig_psnr_ssim(an, data["ssim_intervals"], out)
    fig_band_error(an, out)
    fig_quality_cost(an, timing, out)
    fig_oracle_sure(sel, out)
    fig_vst_gain_iso(an, out)
