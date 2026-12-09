"""Rebuild the last steps of reproduce.py from a complete results folder, without the sweep.

Writes results/sensitivity.json (the post hoc sensitivity analysis) and
results/exploratory.json (exploratory checks from the published per-crop
results); neither is pre-specified. Then writes the report sources
(report/report.tex, report/references.bib and report/data/*.dat) and rewrites
results/SHA256SUMS.txt. No other result file is touched. The PDF is compiled
separately (report/README.md).

Usage: python tools/build_report.py [--results DIR] [--keep-sensitivity]
  --keep-sensitivity  reuse an existing results/sensitivity.json instead of recomputing it
"""

import argparse
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def main() -> int:
    from fourier_denoise import results_io
    from fourier_denoise.io import DEFAULT_RESULTS_DIR

    sys.path.insert(0, HERE)
    from reproduce import write_hashes

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default=DEFAULT_RESULTS_DIR, help="results folder (default: results/)")
    parser.add_argument("--keep-sensitivity", action="store_true")
    args = parser.parse_args()
    results = Path(args.results)
    t0 = time.time()
    if not (args.keep_sensitivity and (results / "sensitivity.json").exists()):
        results_io.sensitivity_and_write(results)
        print(f"[{time.time() - t0:5.0f} s] sensitivity.json written")
    results_io.exploratory_and_write(results)
    print(f"[{time.time() - t0:5.0f} s] exploratory.json written")
    tex = results_io.report_and_write(results)
    print(f"[{time.time() - t0:5.0f} s] {tex} written (with references.bib and data/)")
    n = write_hashes(results)
    print(f"[{time.time() - t0:5.0f} s] SHA-256 of {n} result files written to SHA256SUMS.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
