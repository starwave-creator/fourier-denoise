"""Compute time per method (PROTOCOL.md, Section 7): median of 5 runs on one fixed plane.

The plane is the green G1 plane of the first included crop, in the VST
domain (forward transform, filter and exact unbiased inverse are timed
together). Each method runs at its median oracle parameter: the grid point
at the median position, in grid order, of the per-plane oracle choices. The
times depend on the machine; they go to `timing.json`, outside the
reproducibility check.
"""

from __future__ import annotations

import platform
import time

import numpy as np

from . import config
from .denoise import Domain, DomainPlane
from .noise import input_ab


def median_oracle_params(selections: dict, method: str) -> tuple:
    grid = config.method_grid(method)
    labels = ["|".join(f"{p:g}" for p in t) for t in grid]
    chosen = selections[("vst", method, "oracle")]["params"]
    positions = sorted(labels.index(p) for p in chosen)
    return grid[positions[len(positions) // 2]]


def measure(prep, selections: dict) -> dict:
    crop = prep.included[0]
    ch = 1
    a_in, b_in = input_ab(prep.params_loso[crop.scene], ch, crop.iso, crop.k)
    shape = prep.shapes_loso[crop.scene][ch]
    rows = []
    for method in config.ALL_METHODS:
        params = median_oracle_params(selections, method)
        times = []
        for _ in range(config.TIMING_REPEATS):
            t0 = time.perf_counter()
            dom = Domain("vst", crop.y[ch], a_in, b_in)
            plane = DomainPlane(dom.z, dom.sigma2, shape)
            dom.inverse(plane.run_one(method, params))
            times.append(time.perf_counter() - t0)
        rows.append({"method": method, "params": "|".join(f"{p:g}" for p in params), "median_seconds": float(np.median(times)),
                     "runs_seconds": [float(t) for t in times]})
    return {
        "plane": {"crop": crop.crop_id, "channel": "G1", "domain": "vst", "size": list(crop.y[ch].shape)},
        # The processor string is not recorded: it identifies the machine and adds nothing to the comparison of methods.
        "machine": {"python": platform.python_version(), "numpy": np.__version__, "architecture": platform.machine()},
        "methods": rows,
        "note": "Machine-dependent; not part of the SHA-256 reproducibility check.",
    }
