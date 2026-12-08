"""Deterministic writing and reading of result tables (CSV, gzip CSV, JSON)."""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
from pathlib import Path

import numpy as np


def _cell(v) -> str:
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if math.isnan(v):
            return ""
        return repr(v)
    if isinstance(v, (np.integer,)):
        return str(int(v))
    return str(v)


def csv_text(fields: tuple | list, rows: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(fields)
    for r in rows:
        w.writerow([_cell(v) for v in r])
    return buf.getvalue()


def write_csv(path: Path, fields, rows) -> None:
    path.write_bytes(csv_text(fields, rows).encode("utf-8"))


def write_csv_gz(path: Path, fields, rows) -> None:
    """Gzip with a fixed header (mtime 0, no file name) so the bytes are reproducible."""
    data = csv_text(fields, rows).encode("utf-8")
    with open(path, "wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0, compresslevel=6) as gz:
            gz.write(data)


def read_csv_gz(path: Path) -> tuple[tuple, list]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        fields = tuple(next(reader))
        rows = [r for r in reader]
    return fields, rows


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f) or math.isinf(f):
            return None
        return float(f"{f:.10g}")
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def text_bytes(text: str) -> bytes:
    """UTF-8 with CRLF line ends: every text result has the same bytes on any operating system."""
    return text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


def write_json(path: Path, obj) -> None:
    """Sorted keys, floats rounded to 10 significant digits, CRLF line ends."""
    text = json.dumps(_clean(obj), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_bytes(text_bytes(text))


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
