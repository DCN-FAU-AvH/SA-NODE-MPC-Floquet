"""Readers for the versioned case directories and integrity checks."""

from __future__ import annotations

import csv
import json

import numpy as np

from sanode.io import digest as file_hash
from sanode.io import require


def parse(s):
    if s in ("", None):
        return None
    if s in ("True", "False"):
        return s == "True"
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def read(path):
    with path.open(newline="") as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def median(rows, key):
    a = [r[key] for r in rows if r.get(key) is not None]
    return float(np.median(a)) if a else None


def load(path):
    return json.loads(path.read_text())


def verify(folder):
    """Reject partial, modified or reduced-budget records."""
    meta = load(folder / "manifest.json")
    status = load(folder / "completion.json")
    require(
        not status["failed"] and not meta["config"]["smoke"],
        f"Incomplete or smoke run: {folder}",
    )
    require(meta["config"]["stage"] == folder.name, f"Wrong stage: {folder}")
    for filename, checksum in status["files"].items():
        require(
            file_hash(folder / filename) == checksum,
            f"Changed result: {folder / filename}",
        )
    for i, case in enumerate(meta["cases"]):
        path = folder / f"{i:03d}" / "metrics.json"
        require(load(path)["case"] == case, f"Unexpected case: {path}")
    return meta
