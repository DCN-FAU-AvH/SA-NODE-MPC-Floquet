"""Shared data access for figure scripts: results directory resolution."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

STAGE = os.environ.get("STAGE", "full")
RESULTS = CODE / "results" / STAGE


def results_json(exp: str) -> dict:
    with (RESULTS / exp / "results.json").open() as fh:
        return json.load(fh)


def read_csv(exp: str, name: str) -> list[dict]:
    with (RESULTS / exp / name).open() as fh:
        return list(csv.DictReader(fh))


def npz(exp: str, name: str):
    import numpy as np

    return np.load(RESULTS / exp / name)
