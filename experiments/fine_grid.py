"""Verify the resolution used to score every new Burgers test trajectory."""

from __future__ import annotations

import json

import numpy as np

from sanode.fit_tools import fingerprint
from sanode.galerkin import distance, initial, solve
from sanode.io import ROOT, csv_write, digest, json_write


def cases(c):
    if c["smoke"]:
        raise ValueError("This check covers every held-out initial function")
    for group in range(c["groups"]):
        yield dict(group=group)


def prepare(out, c):
    file = ROOT / "configs" / (c["base"] + ".json")
    b = json.loads(file.read_text())
    x = initial(b["burgers_n"], c["dimension"], b["burgers_seed"])
    np.save(out / "initial.npy", x)
    json_write(
        out / "source.json",
        dict(sha=digest(file), base=b, ic_sha=fingerprint(x[:, : b["high_d"]])),
    )


def run(out, case, c):
    b = json.loads((out.parent / "source.json").read_text())["base"]
    all_samples = np.load(out.parent / "initial.npy")
    ids = np.array_split(np.arange(len(all_samples)), c["groups"])[case["group"]]

    def run_grid(d, ratio):
        return solve(
            all_samples[ids, :d], b["burgers_steps"], b["dt"], b["h"] / ratio, b["nu"]
        )

    reference = run_grid(b["high_d"], 2)
    high = run_grid(c["dimension"], 2)
    fine = run_grid(c["dimension"], 4)
    errors = dict(
        space=distance(reference, high),
        time=distance(high, fine),
        combined=distance(reference, fine),
    )
    np.savez_compressed(out / "differences.npz", indices=ids, **errors)
    table = []
    for j, key in enumerate(ids):
        row = {"ic": int(key)}
        for name, err in errors.items():
            row.update(
                {
                    name + "_max": err[:, j].max(),
                    name + "_rms": np.sqrt(np.mean(err[:, j] ** 2)),
                }
            )
        table.append(row)
    csv_write(out / "grid_errors.csv", table)
    peaks = {k: v.max() for k, v in errors.items()}
    if not (
        peaks["space"] <= c["spatial_tolerance"]
        and peaks["time"] <= c["temporal_tolerance"]
    ):
        raise ArithmeticError(peaks)
    return dict(n=len(ids), peaks=peaks)
