"""Recompute every result file of the study from the crops.

Input: the SID crops in data/sid-crops/crops/, which are not part of this
repository and have to be rebuilt first from a local copy of the dataset with
tools/sid_prepare.py --sid (DATA.md), and the second-camera crops in
data/extra-camera/ (part of the repository).

Steps: data check, data preparation (exposure gains, alignment audit, zone
masks), noise calibration, the parameter sweep of the ten methods in the
linear and VST domains (partial files per crop, resumable), selection rules
(oracle, physical cut, SURE, leave-one-scene-out), metrics, statistics,
hypotheses H1 to H5, the ten secondary comparisons, timing, figures, the
exploratory second-camera analysis (deviation D3), the post hoc sensitivity
analysis and the exploratory checks (neither of them pre-specified) and the
LaTeX source of the report (the PDF is compiled separately, see
report/README.md). Every random draw uses fixed seeds. At the end the SHA-256
of every result file is written to results/SHA256SUMS.txt (timing.json, the
cost figure and the progress log are machine-dependent and left out).

Usage:
    python reproduce.py [--data DIR] [--results DIR] [--workers N]
    python reproduce.py --results DIR --verify results/SHA256SUMS.txt

    --data     folder with manifest.json and crops/ (default: data/sid-crops,
               or the FOURIER_DENOISE_DATA environment variable)
    --results  output folder (default: results/); for any other folder the
               report is written to <folder>/report/ instead of report/
    --workers  processes for the sweep, 1 to 3 (default 1)
    --verify   compare the files in --results with a SHA256SUMS.txt and stop
"""

import argparse
import importlib.util
import os
import shutil
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXCLUDED_FROM_HASH = {"timing.json", "progress.log", "SHA256SUMS.txt"}
# partial/: resumable sweep files; report/: the report of a run outside the package (see report_tex.py).
EXCLUDED_DIRS = {"partial", "report"}
# Files that earlier versions wrote and this one no longer publishes: images derived from SID crops, which are not
# redistributed (DATA.md). They are left out of the sums, and tools/check_public.py fails while any of them is present.
RETIRED = {f"figures/visual_{m}.png" for m in ("noisy", "wiener_measured", "gaussian", "nlm", "wavelet_d4", "reference")}
EXTRA_CAMERA_DATA = os.path.join(HERE, "data", "extra-camera")


def hash_lines(results: Path) -> list:
    from fourier_denoise.figures import MACHINE_DEPENDENT
    from fourier_denoise.io import sha256_file

    lines = []
    for path in sorted(p for p in results.rglob("*") if p.is_file()):
        rel = path.relative_to(results).as_posix()
        if rel.split("/")[0] in EXCLUDED_DIRS or rel in EXCLUDED_FROM_HASH or rel in MACHINE_DEPENDENT or rel in RETIRED:
            continue
        lines.append(f"{sha256_file(str(path))}  {rel}")
    return lines


def write_hashes(results: Path) -> int:
    """Write SHA256SUMS.txt with LF line ends (the format of sha256sum -c)."""
    lines = hash_lines(results)
    (results / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return len(lines)


def verify(results: Path, sums: Path) -> int:
    """Compare the result files in `results` with a SHA256SUMS.txt (for example, the published one)."""
    expected = dict(reversed(line.strip().split("  ", 1)) for line in sums.read_text(encoding="utf-8").splitlines() if line.strip())
    found = dict(reversed(line.split("  ", 1)) for line in hash_lines(results))
    bad = sorted(k for k in expected.keys() | found.keys() if expected.get(k) != found.get(k))
    for k in bad:
        print(f"differs: {k}" if k in expected and k in found else f"missing: {k}" if k in expected else f"extra: {k}")
    print(f"{len(expected) - len([k for k in bad if k in expected])} of {len(expected)} files identical.")
    return 1 if bad else 0


def extra_camera(results: Path) -> int:
    """The exploratory second-camera analysis (tools/extra_camera_denoise.py), when its crops are present."""
    if not os.path.isfile(os.path.join(EXTRA_CAMERA_DATA, "manifest.json")):
        return 0
    spec = importlib.util.spec_from_file_location("extra_camera_denoise", os.path.join(HERE, "tools", "extra_camera_denoise.py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return len(tool.run(EXTRA_CAMERA_DATA, str(results)))


def main() -> int:
    from fourier_denoise import results_io
    from fourier_denoise.io import DEFAULT_RESULTS_DIR, data_dir_from
    from fourier_denoise.pipeline import log_line, merge_partials, run_partial_sweep

    parser = argparse.ArgumentParser(description="Recompute every result file of the study from the crops.")
    parser.add_argument("--data", help="folder with manifest.json and crops/")
    parser.add_argument("--results", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", metavar="SUMS", help="only compare --results with this SHA256SUMS.txt and stop")
    args = parser.parse_args()
    results = Path(args.results)
    if args.verify:
        return verify(results, Path(args.verify))
    data_dir = data_dir_from(args.data)
    results.mkdir(parents=True, exist_ok=True)
    log = results / "progress.log"
    t0 = time.time()

    def step(text):
        log_line(log, text)
        print(f"[{time.time() - t0:7.0f} s] {text}", flush=True)

    step("1/10 data check")
    if not results_io.data_check(data_dir, results):
        print("The data check found problems; see results/data_check.json.")
        return 1
    step("2/10 data preparation and noise calibration")
    prep = results_io.prepare_and_write(data_dir, results)
    step(f"    {len(prep.included)} crops included in {len(prep.scenes)} scenes")
    step("3/10 parameter sweep (resumable)")
    counts = run_partial_sweep(prep, results / "partial", log, workers=args.workers)
    step(f"    sweep: {counts['computed']} crops computed, {counts['skipped']} reused")
    rows = merge_partials(prep, results / "partial")
    step("4/10 selections, hypotheses H1 to H4 and comparisons 1 to 7")
    analysis = results_io.analyze_and_write(rows, results)
    step("5/10 noise results: H5 and comparison 8")
    noise = results_io.noise_and_write(prep, results)
    step("6/10 timing (comparison 9) and quoted state of the art (comparison 10)")
    results_io.timing_and_write(prep, analysis, results)
    results_io.sota_and_write(prep, results)
    results_io.verdicts_and_write(analysis, noise, results)
    step("7/10 figure data and figures")
    results_io.figures_and_write(prep, analysis, results)
    step("8/10 exploratory second-camera analysis (deviation D3)")
    step(f"    {extra_camera(results)} files written in extra_camera/")
    step("9/10 sensitivity analysis and exploratory checks (post hoc, not pre-specified) and the LaTeX source of the report")
    results_io.sensitivity_and_write(results)
    results_io.exploratory_and_write(results)
    tex = results_io.report_and_write(results)
    if shutil.which("pdflatex") and shutil.which("bibtex"):
        step(f"    LaTeX source written to {tex}; compile it with pdflatex, bibtex, pdflatex, pdflatex (report/README.md)")
    else:
        step(f"    LaTeX source written to {tex}; pdflatex or bibtex not found, so the PDF was not built (report/README.md)")
    n = write_hashes(results)
    step(f"10/10 SHA-256 of {n} result files written to SHA256SUMS.txt")
    step(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
