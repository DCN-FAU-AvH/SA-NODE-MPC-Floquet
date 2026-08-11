"""Utility helpers for MPC-SA-NODE experiments: seeding, checkpoint I/O,
CSV logging, and per-run manifest writing."""

from __future__ import annotations

import csv
import json
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import torch


def set_master_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch CPU/CUDA generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: os.PathLike | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_csv(rows: Iterable[Mapping[str, Any]], path: os.PathLike | str) -> Path:
    """Write a list of flat dict rows to CSV. Returns the written path."""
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


def dataclass_rows(items: Iterable[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for item in items:
        if is_dataclass(item):
            out.append(asdict(item))
        elif isinstance(item, Mapping):
            out.append(dict(item))
        else:
            raise TypeError(f"cannot convert {type(item)} to row")
    return out


def write_manifest(manifest: Mapping[str, Any], path: os.PathLike | str) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, default=str)
    return p


def save_model_checkpoint(
    state: Mapping[str, Any], path: os.PathLike | str
) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    torch.save(dict(state), p)
    return p


def pick_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_cuda and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def summarize_switch_times(switch_times: torch.Tensor) -> str:
    vals = [float(t) for t in switch_times.detach().cpu()]
    return "[" + ", ".join(f"{v:.3f}" for v in vals) + "]"


def count_windows(switch_times: torch.Tensor) -> int:
    return max(0, int(switch_times.numel()) - 1)


def expected_total_params(per_window: int, num_windows: int) -> int:
    return per_window * num_windows


def as_float_dict(d: Mapping[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def load_checkpoint(path: os.PathLike | str, map_location: Optional[str] = None) -> Dict[str, Any]:
    return torch.load(Path(path), map_location=map_location)
