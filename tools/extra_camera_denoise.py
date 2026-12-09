"""Exploratory analysis: the study's filters on real sensor noise from a second camera (no reference).

The crops in data/extra-camera (Sony ILCE-7RM5, ISO 10000, 1/1000 s) have no
long-exposure reference, so there is no PSNR or SSIM. This script, which is
outside the confirmatory analysis, does three things for each crop and
Bayer plane, in the linear domain ((raw - black) / (white - black)):

1. Noise estimate without a reference: the plane minus its Gaussian blur
   (sigma 1) is a high-pass residual; pixels are grouped in 16 quantile bins
   of the local mean (blur, sigma 2); in each bin the variance is the squared
   normalized median absolute deviation of the residual divided by the
   high-pass gain (the variance that unit white noise has after the same
   filter); the line Var = a * mean + b is fitted by least squares. If the
   slope comes out negative it is set to 0 and b is the mean variance; a
   negative intercept is floored at 1e-12 (both cases are flagged).
2. Four methods with fixed parameters, using the package code unchanged:
   Wiener with a white-noise spectrum (alpha 3), Gaussian low-pass in
   frequency (sigma 1.7 pixels), Butterworth with the study's physical rule
   (cut-off where the whitened input power falls to twice the noise power,
   order 2) and non-local means with the parameters most often chosen by
   leave-one-scene-out cross-validation in the linear domain of the study
   (read from results/selections.json).
3. No-reference measures, per plane and method:
   - flat_noise_var: robust variance (squared normalized MAD) of the output
     minus its Gaussian blur (sigma 4) over the flat mask, before and after;
     flat_noise_reduction_db = 10 log10(before / after).
   - hf_power_kept: spectral power at radial frequencies of 0.25 cycles per
     pixel and above, output over input. hf_noise_share_input is the share
     of that input power that the noise model explains (close to 1 means
     the high band of the input is almost all noise). mid_power_kept is the
     same ratio for 0.03125 to 0.125 cycles per pixel (coarse detail).
   - edge_highpass_kept: variance of the output minus its blur (sigma 1) over
     the edge mask, output over input (a rough detail measure).
   - method_noise_ratio_flat / _edge: mean of (input - output)^2 over the
     mask divided by the mean estimated noise variance there. Near 1 the
     method removed about the noise; clearly above 1 on edges it also
     removed structure.
   Masks: the four planes are smoothed (sigma 3) and averaged; the edge mask
   is the top 15 % of the gradient magnitude and the flat mask the bottom
   50 % (the study's thresholds), computed once per crop from the input.

Outputs in results/extra_camera/: noise_estimates.json,
no_reference_metrics.json, one comparison figure per crop (fig_<crop>.svg,
with titles, numbers and the panels embedded as PNG) and the same five panels
as a plain PNG strip without text (fig_<crop>.png; from left: noisy input,
Wiener, Gaussian low-pass, Butterworth, non-local means), written by this
script with no metadata chunks. reproduce.py runs this analysis as one of its
steps. Run alone, the script also updates results/SHA256SUMS.txt: it replaces
or adds the lines of the files it wrote and keeps every other line.

Usage:
    python tools/extra_camera_denoise.py [--data data/extra-camera] [--results results]
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import struct
import sys
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fourier_denoise import config  # noqa: E402
from fourier_denoise.denoise import Domain, DomainPlane  # noqa: E402
from fourier_denoise.filters_freq import Spectrum  # noqa: E402
from fourier_denoise.filters_space import gaussian_blur, gaussian_kernel  # noqa: E402
from fourier_denoise.io import normalize, read_raw, sha256_file  # noqa: E402
from fourier_denoise.metrics import zone_masks  # noqa: E402
from fourier_denoise.svg import INK, INK_2, Svg, f  # noqa: E402

DEFAULT_DATA = os.path.join(ROOT, "data", "extra-camera")
DEFAULT_RESULTS = os.path.join(ROOT, "results")
SUBDIR = "extra_camera"
PLANES = ("R", "G1", "B", "G2")
METHODS = ("wiener_white", "gaussian", "butterworth", "nlm")
WIENER_ALPHA = 3.0
GAUSS_SIGMA = 1.7
NOISE_BINS = 16
MASK_PRE_SMOOTH = 3.0
FLAT_DETREND_SIGMA = 4.0
HF_MIN_RHO = 0.25
MID_BAND = (0.03125, 0.125)
NOTE = "Real sensor noise, no reference available"
CREDIT = "anonymous photographer, used with permission; attribution: anonymous, via D. Ramos Lama"
STRIP_GAP = 14  # white pixels between the panels of the PNG strip


def sig(v: float, digits: int = 6):
    """Round to significant digits so that the JSON does not depend on the last bits of floating point."""
    if v is None or not np.isfinite(v):
        return None
    return float(f"{float(v):.{digits}g}")


def robust_var(x: np.ndarray) -> float:
    med = np.median(x)
    return float((1.4826 * np.median(np.abs(x - med))) ** 2)


def highpass_gain(sigma: float) -> float:
    """Variance of x - blur(x, sigma) for unit white noise (inner kernel; the mirror boundary is ignored)."""
    k = gaussian_kernel(sigma)
    k2 = np.outer(k, k)
    delta = np.zeros_like(k2)
    delta[k2.shape[0] // 2, k2.shape[1] // 2] = 1.0
    return float(np.sum((delta - k2) ** 2))


def estimate_noise(plane: np.ndarray) -> dict:
    gain = highpass_gain(1.0)
    high = (plane - gaussian_blur(plane, 1.0)).ravel()
    mean = gaussian_blur(plane, 2.0).ravel()
    order = np.argsort(mean, kind="stable")
    xs, ys = [], []
    for part in np.array_split(order, NOISE_BINS):
        xs.append(float(np.mean(mean[part])))
        ys.append(robust_var(high[part]) / gain)
    x, y = np.array(xs), np.array(ys)
    a, b = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
    clipped = bool(a <= 0)
    if clipped:
        a, b = 0.0, float(np.mean(y))
    pred = a * x + b
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / float(np.sum((y - y.mean()) ** 2)) if np.ptp(y) > 0 else None
    floored = bool(b < 1e-12)
    return {"a": float(a), "b": float(max(b, 1e-12)), "slope_clipped_to_zero": clipped,
            "intercept_floored": floored, "intercept_fitted": float(b), "r2": r2,
            "bins_mean": xs, "bins_variance": ys}


def nlm_loso_params(results: str) -> tuple[tuple, dict]:
    with open(os.path.join(results, "selections.json"), "r", encoding="utf-8") as fh:
        sel = json.load(fh)
    counts = collections.Counter(sel["selections"]["linear/nlm/loso"]["params"])
    best = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    p, s, c = best.split("|")
    return (int(p), int(s), float(c)), dict(sorted(counts.items()))


def band_power(x: np.ndarray, lo: float, hi: float = np.inf) -> float:
    spec = Spectrum(x)
    band = (spec.rho >= lo) & (spec.rho < hi)
    return float(spec.periodogram()[band].mean())


def hf_power(x: np.ndarray) -> float:
    return band_power(x, HF_MIN_RHO)


def plane_metrics(y: np.ndarray, out: np.ndarray, var_map: np.ndarray, edge: np.ndarray, flat: np.ndarray) -> dict:
    flat_in = robust_var((y - gaussian_blur(y, FLAT_DETREND_SIGMA))[flat])
    flat_out = robust_var((out - gaussian_blur(out, FLAT_DETREND_SIGMA))[flat])
    edge_in = float(np.var((y - gaussian_blur(y, 1.0))[edge]))
    edge_out = float(np.var((out - gaussian_blur(out, 1.0))[edge]))
    diff2 = (y - out) ** 2
    return {
        "flat_noise_var_before": flat_in,
        "flat_noise_var_after": flat_out,
        "flat_noise_reduction_db": 10.0 * np.log10(flat_in / flat_out) if flat_out > 0 else None,
        "hf_power_kept": hf_power(out) / hf_power(y),
        "mid_power_kept": band_power(out, *MID_BAND) / band_power(y, *MID_BAND),
        "edge_highpass_kept": edge_out / edge_in if edge_in > 0 else None,
        "method_noise_ratio_flat": float(diff2[flat].mean() / var_map[flat].mean()),
        "method_noise_ratio_edge": float(diff2[edge].mean() / var_map[edge].mean()),
    }


def rounded(d):
    if isinstance(d, dict):
        return {k: rounded(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [rounded(v) for v in d]
    if isinstance(d, (bool, str)) or d is None:
        return d
    if isinstance(d, (int, np.integer)):
        return int(d)
    return sig(d)


def write_json(path: str, data) -> None:
    text = json.dumps(rounded(data), indent=1, ensure_ascii=False) + "\n"
    with open(path, "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write(text)


# ---------------------------------------------------------------------- figure

def png_rgb_bytes(img: np.ndarray) -> bytes:
    a = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


class Display:
    """One colour mapping per crop, taken from the noisy input and used for every panel."""

    def __init__(self, planes: np.ndarray):
        rgb = self._rgb(planes)
        means = np.maximum(rgb.reshape(-1, 3).mean(axis=0), 1e-12)
        self.balance = means.mean() / means
        self.top = float(np.percentile(rgb * self.balance, 99.5)) or 1.0

    @staticmethod
    def _rgb(planes: np.ndarray) -> np.ndarray:
        return np.stack([planes[0], 0.5 * (planes[1] + planes[3]), planes[2]], axis=-1)

    def image(self, planes: np.ndarray) -> np.ndarray:
        return np.clip(self._rgb(planes) * self.balance / self.top, 0.0, 1.0) ** (1.0 / 2.2)


def method_title(method: str, params: dict) -> list[str]:
    if method == "noisy":
        return ["Noisy input", "(raw crop, no filter)"]
    if method == "wiener_white":
        return ["Wiener, white-noise spectrum", f"alpha = {WIENER_ALPHA:g}"]
    if method == "gaussian":
        return ["Gaussian low-pass (Fourier)", f"sigma = {GAUSS_SIGMA:g} px"]
    if method == "butterworth":
        lo, hi = min(params["butterworth_cutoffs"]), max(params["butterworth_cutoffs"])
        cut = f"{lo:.3f}" if abs(hi - lo) < 5e-4 else f"{lo:.3f} to {hi:.3f}"
        return ["Butterworth, order 2", f"cut-off {cut} cycles/px"]
    p, s, c = params["nlm"]
    return ["Non-local means", f"patch {p}, search {s}, h = {c:g} sigma"]


def figure(crop: dict, images: dict, summary: dict, params: dict) -> str:
    side, gap, left, top = 256, 14, 20, 74
    width = left * 2 + 5 * side + 4 * gap
    height = top + 36 + side + 60 + 80
    order = ("noisy",) + METHODS
    title = f"Second camera, crop {crop['crop_id']} ({crop['description']}): the study's filters on real sensor noise"
    desc = (f"{NOTE}. Five panels of the same 512 x 512 sensor-pixel crop (Sony alpha 7R V, ISO 10000, 1/1000 s): "
            "noisy input, Wiener with white-noise spectrum, Gaussian low-pass, Butterworth and non-local means. "
            "Under each filtered panel: drop of the noise variance in flat areas and share of middle- and high-frequency power kept.")
    svg = Svg(width, height, title, desc)
    svg.text(left, 22, title, 13, weight="bold")
    svg.text(left, 40, f"{NOTE}: the numbers are no-reference measurements, not PSNR or SSIM.", 11, color="#b3261e", weight="bold")
    svg.text(left, 56, "Sony alpha 7R V, ISO 10000, 1/1000 s, f/2.8. Each filter runs on the four Bayer planes in linear raw units.", 10, color=INK_2)
    for i, m in enumerate(order):
        x = left + i * (side + gap)
        lines = method_title(m, params)
        svg.text(x, top + 12, lines[0], 11, weight="bold")
        svg.text(x, top + 27, lines[1], 10, color=INK_2)
        data = base64.b64encode(png_rgb_bytes(images[m])).decode("ascii")
        svg.add(f'<image x="{f(x)}" y="{f(top + 36)}" width="{side}" height="{side}" style="image-rendering:pixelated" href="data:image/png;base64,{data}"/>')
        yb = top + 36 + side + 16
        if m == "noisy":
            svg.text(x, yb, "Starting point of the numbers", 10, color=INK_2)
            svg.text(x, yb + 15, "on the right (0 dB, 100 %, 100 %).", 10, color=INK_2)
        else:
            s = summary[m]
            svg.text(x, yb, f"Flat-area noise: {s['flat_noise_reduction_db']:.1f} dB lower", 10)
            svg.text(x, yb + 15, f"Middle-band power kept: {100 * s['mid_power_kept']:.1f} %", 10)
            svg.text(x, yb + 30, f"High-band power kept: {100 * s['hf_power_kept']:.2f} %", 10)
    yn = top + 36 + side + 76
    notes = [
        "Display: half resolution (R, mean of the two greens, B), with the same grey-world balance, white point (99.5th percentile of the noisy input) and gamma 1/2.2 in every panel.",
        "Flat-area noise: robust variance of the image minus its blur (sigma 4) in the flattest half of the crop, averaged in dB over the four planes. More smoothing always scores higher here.",
        "Middle band: 0.03 to 0.125 cycles/px (coarse detail); high band: 0.25 cycles/px and above, which at this noise level is almost all noise in the input. Both are filtered over noisy power.",
        f"Crops: {CREDIT} (CC BY 4.0). Numbers per plane in results/extra_camera/no_reference_metrics.json.",
    ]
    for i, line in enumerate(notes):
        svg.text(left, yn + 15 * i, line, 10, color=INK_2)
    return svg.to_string().replace("\n", "\r\n")


def strip_png(images: dict) -> bytes:
    """The five panels side by side on white, as one RGB PNG (IHDR, IDAT and IEND only: no text, time or other metadata)."""
    order = ("noisy",) + METHODS
    h, w, _ = images["noisy"].shape
    strip = np.ones((h, len(order) * w + (len(order) - 1) * STRIP_GAP, 3))
    for i, m in enumerate(order):
        x = i * (w + STRIP_GAP)
        strip[:, x:x + w] = images[m]
    return png_rgb_bytes(strip)


# ---------------------------------------------------------------------- hashes

def update_sums(results: str, written: list[str]) -> int:
    """Replace or add the SHA-256 lines of the files just written in results/SHA256SUMS.txt; every other line is kept.

    The file is written with LF line ends and sorted as reproduce.py sorts it. Returns the number of lines replaced or added.
    """
    path = os.path.join(results, "SHA256SUMS.txt")
    if not os.path.isfile(path):
        return 0
    with open(path, "rb") as fh:
        lines = [ln for ln in fh.read().decode("utf-8").splitlines() if ln.strip()]
    by_name = {ln.split("  ", 1)[1]: ln for ln in lines}
    for p in written:
        rel = os.path.relpath(p, results).replace(os.sep, "/")
        by_name[rel] = f"{sha256_file(p)}  {rel}"
    merged = [by_name[k] for k in sorted(by_name, key=lambda name: tuple(name.split("/")))]
    with open(path, "wb") as fh:
        fh.write(("\n".join(merged) + "\n").encode("utf-8"))
    return len(written)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    args = parser.parse_args()
    written = run(args.data, args.results)
    n = update_sums(args.results, sorted(written))
    print(f"Written {len(written)} files in {os.path.join(args.results, SUBDIR)}; {n} lines replaced or added in SHA256SUMS.txt")
    return 0


def run(data: str, results: str) -> list[str]:
    """Run the exploratory analysis on the crops in `data`; write its files in <results>/extra_camera and return their paths."""
    with open(os.path.join(data, "manifest.json"), "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    nlm_params, nlm_counts = nlm_loso_params(results)
    out_dir = os.path.join(results, SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    noise_out, metrics_out, written = {}, {}, []
    for entry in manifest["crops"]:
        cid = entry["crop_id"]
        sha = sha256_file(os.path.join(data, entry["file"]))
        if sha != entry["sha256"]:
            sys.exit(f"{cid}: SHA-256 does not match the manifest")
        planes = normalize(read_raw(data, entry), entry["black_levels"], entry["white_level"])
        edge, flat, _ = zone_masks(np.stack([gaussian_blur(p, MASK_PRE_SMOOTH) for p in planes]))
        noise_out[cid], per_plane = {}, {}
        outputs = {m: np.zeros_like(planes) for m in METHODS}
        cutoffs = []
        for c, name in enumerate(PLANES):
            y = planes[c]
            est = estimate_noise(y)
            noise_out[cid][name] = est
            dom = Domain("linear", y, est["a"], est["b"])
            dp = DomainPlane(dom.z, dom.sigma2, None)
            phys = dp.physical_params()
            cutoffs.append(phys["butterworth"][0])
            run = {
                "wiener_white": ("wiener_white", (WIENER_ALPHA,)),
                "gaussian": ("gaussian", (GAUSS_SIGMA,)),
                "butterworth": ("butterworth", phys["butterworth"]),
                "nlm": ("nlm", nlm_params),
            }
            band = dp.spec.rho >= HF_MIN_RHO
            share = min(1.0, dom.sigma2 * float(dp.mfac[band].mean()) / hf_power(y))
            mid = (dp.spec.rho >= MID_BAND[0]) & (dp.spec.rho < MID_BAND[1])
            mid_share = min(1.0, dom.sigma2 * float(dp.mfac[mid].mean()) / band_power(y, *MID_BAND))
            per_plane[name] = {"noise_sigma2": dom.sigma2, "butterworth_cutoff": phys["butterworth"][0],
                               "hf_noise_share_input": share, "mid_noise_share_input": mid_share}
            for m, (method, params) in run.items():
                out = dom.inverse(dp.run_one(method, params))
                outputs[m][c] = out
                per_plane[name][m] = plane_metrics(y, out, dom.var_map, edge, flat)
        summary = {}
        for m in METHODS:
            rows = [per_plane[n][m] for n in PLANES]
            summary[m] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if all(r[k] is not None for r in rows)}
        best = max(METHODS, key=lambda m: summary[m]["flat_noise_reduction_db"])
        metrics_out[cid] = {
            "description": entry["description"],
            "edge_pixels": int(edge.sum()), "flat_pixels": int(flat.sum()),
            "hf_noise_share_input": float(np.mean([per_plane[n]["hf_noise_share_input"] for n in PLANES])),
            "mid_noise_share_input": float(np.mean([per_plane[n]["mid_noise_share_input"] for n in PLANES])),
            "largest_flat_noise_reduction": best,
            "summary_mean_over_planes": summary,
            "planes": per_plane,
        }
        disp = Display(planes)
        images = {"noisy": disp.image(planes)}
        images.update({m: disp.image(outputs[m]) for m in METHODS})
        fig_params = {"butterworth_cutoffs": cutoffs, "nlm": nlm_params}
        path = os.path.join(out_dir, f"fig_{cid}.svg")
        with open(path, "wb") as fh:
            fh.write(figure(entry, images, summary, fig_params).encode("utf-8"))
        written.append(path)
        path = os.path.join(out_dir, f"fig_{cid}.png")
        with open(path, "wb") as fh:
            fh.write(strip_png(images))
        written.append(path)
        print(f"{cid}: largest flat-area noise drop {best} ({summary[best]['flat_noise_reduction_db']:.2f} dB); "
              + ", ".join(f"{m} {summary[m]['flat_noise_reduction_db']:.2f} dB / HF kept {100 * summary[m]['hf_power_kept']:.1f} %" for m in METHODS))

    overall = {m: {k: float(np.mean([metrics_out[c]["summary_mean_over_planes"][m][k] for c in metrics_out]))
                   for k in ("flat_noise_reduction_db", "hf_power_kept", "mid_power_kept", "edge_highpass_kept", "method_noise_ratio_flat", "method_noise_ratio_edge")}
               for m in METHODS}
    header = {
        "note": NOTE + ". Exploratory analysis added after the study, which followed a pre-specified protocol; it does not change any hypothesis or verdict.",
        "data": f"data/extra-camera (Sony ILCE-7RM5, ISO 10000, 1/1000 s; {CREDIT}; CC BY 4.0)",
        "domain": "linear: (raw - black) / (white - black), per Bayer plane",
    }
    noise_json = dict(header)
    noise_json["method"] = ("Robust variance (squared normalized MAD) of the plane minus its Gaussian blur (sigma 1), divided by the "
                            "high-pass gain, in 16 quantile bins of the local mean (blur, sigma 2); least-squares fit Var = a * mean + b.")
    noise_json["caveat"] = ("Rough estimates: with only a few photons per pixel the MAD underestimates the variance "
                            "(PROTOCOL.md, deviation D1), and spatially correlated noise inflates or deflates the high-pass residual.")
    noise_json["highpass_gain"] = highpass_gain(1.0)
    noise_json["crops"] = noise_out
    metrics_json = dict(header)
    metrics_json["parameters"] = {
        "wiener_white_alpha": WIENER_ALPHA,
        "gaussian_sigma_px": GAUSS_SIGMA,
        "butterworth": "physical rule of the study, order 2; cut-off per plane in planes.<plane>.butterworth_cutoff",
        "nlm_patch_search_factor": list(nlm_params),
        "nlm_choice": "most frequent leave-one-scene-out choice in the linear domain of the study (results/selections.json)",
        "nlm_loso_counts": nlm_counts,
    }
    metrics_json["definitions"] = {
        "flat_noise_reduction_db": "10 log10 of the robust variance of (image - blur sigma 4) over the flat mask, input over output",
        "hf_power_kept": "mean periodogram power at rho >= 0.25 cycles/px (mirror extension), output over input",
        "hf_noise_share_input": "share of the input power at rho >= 0.25 cycles/px explained by the estimated noise (capped at 1)",
        "mid_power_kept": "mean periodogram power at 0.03125 <= rho < 0.125 cycles/px, output over input (coarse detail such as the cone stripes)",
        "mid_noise_share_input": "share of the input power in that middle band explained by the estimated noise (capped at 1)",
        "edge_highpass_kept": "variance of (image - blur sigma 1) over the edge mask, output over input",
        "method_noise_ratio_flat": "mean (input - output)^2 over the flat mask divided by the mean estimated noise variance there",
        "method_noise_ratio_edge": "the same over the edge mask; well above the flat value means structure was removed on edges",
        "masks": "planes smoothed (sigma 3) and averaged; edge = top 15 % of gradient magnitude, flat = bottom 50 %",
    }
    metrics_json["mean_over_crops"] = overall
    metrics_json["crops"] = metrics_out
    for name, data in (("noise_estimates.json", noise_json), ("no_reference_metrics.json", metrics_json)):
        path = os.path.join(out_dir, name)
        write_json(path, data)
        written.append(path)
    return written


if __name__ == "__main__":
    sys.exit(main())
