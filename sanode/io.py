"""Portable outputs, deterministic digests and case-level provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import resource
import sys
from pathlib import Path

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, data):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False, default=convert)
        + "\n"
    )
    tmp.replace(path)


def csv_write(path, rows):
    keys = dict.fromkeys(k for r in rows for k in r)
    if not keys:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)


def csv_read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def peak_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def environment():
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=str(torch.__version__),
        system=platform.system(),
        platform=platform.machine(),
        slurm_job=os.getenv("SLURM_JOB_ID"),
        cpus=os.getenv("SLURM_CPUS_PER_TASK"),
        threads=torch.get_num_threads(),
    )


def require(test, reason):
    if not test:
        raise ValueError(reason)


def settings(name):
    """The two oscillator schedules share all sampling and optimization settings."""
    schedules = {"osc_fixed": "fixed", "osc_switch": "adaptive"}
    key = "oscillators" if name in schedules else name
    cfg = json.loads((ROOT / "configs" / (key + ".json")).read_text())
    if name in schedules:
        cfg["group"] = schedules[name]
    return cfg
