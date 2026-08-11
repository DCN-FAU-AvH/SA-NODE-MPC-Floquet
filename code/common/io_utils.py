"""Run artefact I/O: manifests, results JSON, CSV series, seeding.

Every experiment run writes into results/<stage>/<name>/ :
  manifest.json   config echo + environment (versions, host, timestamp)
  results.json    all scalar results the paper quotes
  *.csv / *.npz   series for the figure scripts
"""

from __future__ import annotations

import csv
import json
import platform
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import numpy as np
import torch


def set_master_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def environment_info() -> Dict[str, str]:
    import scipy

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def write_manifest(config: Mapping[str, Any], out_dir) -> Path:
    out_dir = ensure_dir(out_dir)
    manifest = {"config": dict(config), "environment": environment_info()}
    p = out_dir / "manifest.json"
    with p.open("w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, default=str)
    return p


def write_results(results: Mapping[str, Any], out_dir) -> Path:
    out_dir = ensure_dir(out_dir)
    p = out_dir / "results.json"
    with p.open("w") as fh:
        json.dump(results, fh, indent=2, sort_keys=True, default=str)
    return p


def write_csv(rows: Iterable[Mapping[str, Any]], path) -> Path:
    rows = list(rows)
    if not rows:
        raise ValueError("no rows to write")
    fieldnames = sorted({k for row in rows for k in row.keys()})
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return p


