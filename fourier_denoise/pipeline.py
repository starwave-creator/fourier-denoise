"""Robust execution of the parameter sweep: one partial file per crop, a progress log and a watchdog.

- Every crop is swept on its own and written to `results/partial/<crop>.csv.gz`
  with a small `<crop>.done.json` (row count and SHA-256). A later run skips
  the crops whose partial file is complete and matches its SHA-256.
- Progress lines (time, crop, channel, domain, method, seconds) are appended
  to `results/progress.log` after every method, so a stalled run is visible.
- With several workers, at most three processes run at once. If a worker
  fails, or nothing is written to the log for ten minutes, the pool is shut
  down and the remaining crops run in the main process.

On Windows every worker process imports the calling script again, so callers
must keep all work under `if __name__ == "__main__":`.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .study import ROW_FIELDS, expected_rows_per_crop, sweep_crop
from .tables import csv_text, read_csv_gz, write_csv_gz

MAX_WORKERS = 3
STALL_SECONDS = 600

# Columns of ROW_FIELDS that hold text or integers; the rest are floats.
_TEXT_FIELDS = {"crop", "scene", "domain", "method", "params", "kind"}
_INT_FIELDS = {"ratio", "iso", "channel"}


def log_line(log_path: Path, text: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"{stamp} {text}\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def partial_paths(partial_dir: Path, crop_id: str) -> tuple[Path, Path]:
    return partial_dir / f"{crop_id}.csv.gz", partial_dir / f"{crop_id}.done.json"


def partial_is_valid(partial_dir: Path, crop_id: str) -> bool:
    data, done = partial_paths(partial_dir, crop_id)
    if not (data.is_file() and done.is_file()):
        return False
    try:
        info = json.loads(done.read_text(encoding="utf-8"))
        if info.get("sha256") != _sha256(data) or info.get("rows") != expected_rows_per_crop():
            return False
        fields, rows = read_csv_gz(data)
        return tuple(fields) == ROW_FIELDS and len(rows) == expected_rows_per_crop()
    except (OSError, ValueError, EOFError):
        return False


def sweep_one(job: tuple, partial_dir: str, log_path: str) -> str:
    """Sweep one crop and write its partial file (runs in a worker or in the main process)."""
    partial_dir, log_path = Path(partial_dir), Path(log_path)
    crop = job[0]
    start = time.time()
    last = [start]

    def progress(ch, domain, method):
        now = time.time()
        log_line(log_path, f"crop={crop.crop_id} channel={ch} domain={domain} method={method} seconds={now - last[0]:.1f}")
        last[0] = now

    rows = sweep_crop(job, progress)
    if len(rows) != expected_rows_per_crop():
        raise RuntimeError(f"{crop.crop_id}: {len(rows)} rows, expected {expected_rows_per_crop()}")
    data, done = partial_paths(partial_dir, crop.crop_id)
    tmp = data.with_suffix(".tmp")
    write_csv_gz(tmp, ROW_FIELDS, rows)
    os.replace(tmp, data)
    done.write_text(json.dumps({"crop": crop.crop_id, "rows": len(rows), "sha256": _sha256(data)}, sort_keys=True) + "\r\n", encoding="utf-8", newline="")
    log_line(log_path, f"crop={crop.crop_id} done rows={len(rows)} seconds={time.time() - start:.1f}")
    return crop.crop_id


def _log_age(log_path: Path) -> float:
    try:
        return time.time() - os.path.getmtime(log_path)
    except OSError:
        return 0.0


def run_partial_sweep(prep, partial_dir: Path, log_path: Path, workers: int = 1) -> dict:
    """Sweep every included crop that has no valid partial file. Returns counts of skipped and computed crops."""
    partial_dir.mkdir(parents=True, exist_ok=True)
    jobs = {c.crop_id: (c, prep.params_loso[c.scene], prep.shapes_loso[c.scene]) for c in prep.included}
    todo = [cid for cid in jobs if not partial_is_valid(partial_dir, cid)]
    skipped = len(jobs) - len(todo)
    log_line(log_path, f"sweep start: {len(jobs)} crops, {skipped} already done, {len(todo)} to run, workers={workers}")
    workers = max(1, min(int(workers), MAX_WORKERS))
    remaining = list(todo)
    if workers > 1 and len(remaining) > 1:
        remaining = _run_pool(jobs, remaining, partial_dir, log_path, workers)
    for cid in remaining:
        if not partial_is_valid(partial_dir, cid):
            sweep_one(jobs[cid], str(partial_dir), str(log_path))
    bad = [cid for cid in jobs if not partial_is_valid(partial_dir, cid)]
    if bad:
        raise RuntimeError(f"partial files missing or invalid after the sweep: {bad}")
    log_line(log_path, "sweep complete")
    return {"crops": len(jobs), "skipped": skipped, "computed": len(todo)}


def _run_pool(jobs: dict, todo: list, partial_dir: Path, log_path: Path, workers: int) -> list:
    """Run crops in a process pool with at most `workers` in flight; return the crops still to run."""
    pending = list(todo)
    finished: set[str] = set()
    pool = cf.ProcessPoolExecutor(max_workers=workers)
    in_flight: dict = {}
    try:
        while pending or in_flight:
            while pending and len(in_flight) < workers:
                cid = pending.pop(0)
                in_flight[pool.submit(sweep_one, jobs[cid], str(partial_dir), str(log_path))] = cid
            done, _ = cf.wait(in_flight, timeout=60, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                cid = in_flight.pop(fut)
                fut.result()  # raises if the worker failed
                finished.add(cid)
            if not done and _log_age(log_path) > STALL_SECONDS:
                raise TimeoutError(f"no progress written for {STALL_SECONDS} s")
    except Exception as err:  # noqa: BLE001 - any worker failure falls back to one process
        log_line(log_path, f"pool stopped ({type(err).__name__}: {err}); continuing in one process")
        for proc in list(getattr(pool, "_processes", {}).values()):
            proc.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        return [cid for cid in todo if cid not in finished]
    pool.shutdown(wait=True)
    return []


def parse_rows(rows: list) -> list:
    """Convert CSV text rows back to typed values (empty cells become NaN)."""
    kinds = []
    for f in ROW_FIELDS:
        kinds.append("t" if f in _TEXT_FIELDS else ("i" if f in _INT_FIELDS else "f"))
    out = []
    for r in rows:
        typed = []
        for v, k in zip(r, kinds):
            if k == "t":
                typed.append(v)
            elif k == "i":
                typed.append(int(v))
            else:
                typed.append(float(v) if v != "" else np.nan)
        out.append(typed)
    return out


def merge_partials(prep, partial_dir: Path) -> list:
    """Typed rows of every included crop, in the fixed crop order."""
    rows = []
    for c in prep.included:
        data, _ = partial_paths(partial_dir, c.crop_id)
        _, text_rows = read_csv_gz(data)
        rows.extend(parse_rows(text_rows))
    return rows


def sweep_text(rows: list) -> str:
    return csv_text(ROW_FIELDS, rows)
