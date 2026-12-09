"""The steps of reproduce.py that write result files (JSON with sorted keys, gzip CSV with a fixed header)."""

from __future__ import annotations

from pathlib import Path

from . import config
from .analysis import Sweep, analyze
from .datacheck import check_data
from .noise_analysis import calibration_report, residual_spectrum_2d, synthetic_vs_real, whiteness
from .sota import state_of_the_art
from .study import ROW_FIELDS, prepare
from .tables import write_csv_gz, write_json
from .timing import measure

RAW_SCALE = 16383.0 - 512.0  # white minus black, to report offsets in raw units


def data_check(data_dir: str, results: Path) -> bool:
    report = check_data(data_dir)
    write_json(results / "data_check.json", report)
    return not report["problems"]


def prepare_and_write(data_dir: str, results: Path):
    prep = prepare(data_dir)
    scenes = {}
    for scene, g in sorted(prep.gains.items()):
        first = next(c for c in prep.crops if c.scene == scene)
        scenes[scene] = {
            "iso": first.iso, "nominal_ratio": g["nominal"], "gain_through_origin": g["k_through_origin"],
            "gain_with_offset": g["k"], "offsets_normalized": [float(v) for v in g["offsets"]],
            "offsets_raw_units": [float(v) * RAW_SCALE for v in g["offsets"]],
            "crops_included": sum(1 for c in prep.included if c.scene == scene),
        }
    alignment = [{"crop": c.crop_id, "scene": c.scene, **c.alignment} for c in prep.crops]
    excluded = [a["crop"] for a in alignment if a["excluded"]]
    excluded_scenes = sorted(s for s, v in scenes.items() if v["crops_included"] == 0)
    write_json(results / "data_preparation.json", {
        "scenes": scenes, "alignment": alignment, "excluded_crops": excluded, "excluded_scenes": excluded_scenes,
        "included_crops": [c.crop_id for c in prep.included], "max_shift_plane_pixels": config.ALIGN_MAX_SHIFT,
    })
    write_json(results / "noise_calibration.json", calibration_report(prep))
    return prep


def _selection_block(sw: Sweep, sel: dict) -> dict:
    return {"psnr": sel["crop"]["psnr"], "ssim": sel["crop"]["ssim"], "psnr_edge": sel["crop"]["psnr_edge"],
            "psnr_flat": sel["crop"]["psnr_flat"], "params": sel["params"]}


def analyze_and_write(rows: list, results: Path) -> dict:
    write_csv_gz(results / "sweep.csv.gz", ROW_FIELDS, rows)
    sw = Sweep(rows, ROW_FIELDS)
    res = analyze(sw)
    selections = {f"{d}/{m}/{r}": _selection_block(sw, v) for (d, m, r), v in res["selections"].items()}
    crops = [{"crop": c, "scene": sw.crop_scene[c], "iso": sw.crop_iso[c], "ratio": sw.crop_ratio[c]} for c in sw.crops]
    noisy = res["noisy_crop"]["crop"]
    write_json(results / "selections.json", {
        "crops": crops, "planes": sw.plane_info, "noisy": {k: noisy[k] for k in ("psnr", "ssim", "psnr_edge", "psnr_flat")},
        "selections": selections,
        "physical_rho": {d: sw.physical_rho[d] for d in config.DOMAINS},
    })
    out = {k: v for k, v in res.items() if k not in ("selections", "noisy_crop")}
    write_json(results / "analysis.json", out)
    return {"analysis": out, "sweep": sw, "selections": res["selections"]}


def noise_and_write(prep, results: Path) -> dict:
    h5 = whiteness(prep)
    c8 = synthetic_vs_real(prep)
    spec2d = residual_spectrum_2d(prep, ch=1)
    noise = {"H5": h5, "C8": c8, "residual_spectrum_2d_G1": spec2d}
    write_json(results / "noise_results.json", noise)
    return noise


def timing_and_write(prep, analysis: dict, results: Path) -> None:
    write_json(results / "timing.json", measure(prep, analysis["selections"]))


def sota_and_write(prep, results: Path) -> None:
    write_json(results / "state_of_the_art.json", state_of_the_art(len(prep.included)))


def _test_line(r: dict) -> dict:
    return {"mean_db": r["mean"], "ci95": [r["low"], r["high"]], "p_holm": r.get("p_holm"), "p": r["wilcoxon"]["p"],
            "rank_biserial": r["wilcoxon"]["rank_biserial"], "scenes": r["scenes"]}


def verdicts_and_write(analysis: dict, noise: dict, results: Path) -> dict:
    a = analysis["analysis"]
    h = a["hypotheses"]
    v = {
        "H1": {"statement": "The Wiener filter with the measured noise spectrum beats the fixed cuts (ideal, Gaussian, Butterworth) in PSNR.",
               "verdict": h["H1"]["verdict"], "tests": {r["against"]: _test_line(r) for r in h["H1"]["tests"]}},
        "H2": {"statement": "The generalized Anscombe transform improves the Fourier filters, and more so at higher ISO.",
               "verdict": h["H2"]["verdict"], "tests": {r["method"]: _test_line(r) for r in h["H2"]["tests"]},
               "trend": h["H2"]["trend"]},
        "H3": {"statement": "Non-local means and wavelets beat the Fourier filters in edge zones.",
               "verdict": h["H3"]["verdict"], "best_fourier": a["best_fourier"], "best_wavelet": a["best_wavelet"],
               "tests": {r["method"]: _test_line(r) for r in h["H3"]["tests"]}},
        "H4": {"statement": "The parameter chosen with SURE stays within 0.5 dB of the oracle.",
               "verdict": h["H4"]["verdict"],
               "tests": {r["method"]: {"gap_db": r["mean"], "ci95": [r["low"], r["high"]], "below_0_5_db": r["below_threshold"]} for r in h["H4"]["tests"]}},
        "H5": {"statement": "The real sensor noise is not white (the residual spectrum is not flat).",
               "verdict": noise["H5"]["verdict"],
               "tests": {t["channel"]: {"log2_ratio": t["mean"], "ci95": [t["low"], t["high"]], "excludes_zero": t["excludes_zero"],
                                        "p_holm": t["p_holm"]} for t in noise["H5"]["tests"]}},
    }
    write_json(results / "verdicts.json", v)
    return v


def figures_and_write(prep, analysis: dict, results: Path) -> None:
    from .figures import build_all

    build_all(prep, analysis, results)


def sensitivity_and_write(results: Path) -> dict:
    """Post hoc sensitivity analysis (not pre-specified): results/sensitivity.json."""
    from .sensitivity import sensitivity_and_write as write

    return write(results)


def exploratory_and_write(results: Path) -> dict:
    """Exploratory checks from the published per-crop results (not pre-specified): results/exploratory.json."""
    from .exploratory import exploratory_and_write as write

    return write(results)


def report_and_write(results: Path) -> Path:
    """The LaTeX source of the report (report.tex, references.bib, data/*.dat); the PDF is compiled separately."""
    from .report_tex import build_report_tex

    return build_report_tex(results)
