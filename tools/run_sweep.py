"""Run only the parameter sweep (the long step of reproduce.py), with partial files per crop.

Useful to split the computation: the sweep can be stopped and started again,
and the crops already done are skipped. `reproduce.py` runs this same step
and then everything else.

Usage: python tools/run_sweep.py [--data DIR] [--results DIR] [--workers N] [--limit N]
  --workers  processes (1 to 3; default 1)
  --limit    sweep only the first N included crops (timing check)
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    from fourier_denoise.io import DEFAULT_RESULTS_DIR, data_dir_from
    from fourier_denoise.pipeline import log_line, run_partial_sweep
    from fourier_denoise.study import prepare

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder with manifest.json and crops/ (default: data/sid-crops)")
    parser.add_argument("--results", default=DEFAULT_RESULTS_DIR, help="results folder (default: results/)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    log = results / "progress.log"
    t0 = time.time()
    prep = prepare(data_dir_from(args.data))
    log_line(log, f"prepared in {time.time() - t0:.1f} s: {len(prep.included)} crops included")
    if args.limit:
        prep.included = prep.included[: args.limit]
    counts = run_partial_sweep(prep, results / "partial", log, workers=args.workers)
    print(f"Sweep: {counts['crops']} crops ({counts['skipped']} skipped, {counts['computed']} computed) in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
