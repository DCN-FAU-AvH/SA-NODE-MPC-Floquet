"""Shared plumbing for experiment runners: path setup, config loading."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

RESULTS_ROOT = CODE_ROOT / "results"


def load_config() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to YAML config")
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(args.config)
    return cfg


def out_dir_for(cfg: dict, name: str) -> Path:
    stage = cfg.get("stage", "smoke")
    p = RESULTS_ROOT / stage / name
    p.mkdir(parents=True, exist_ok=True)
    return p
