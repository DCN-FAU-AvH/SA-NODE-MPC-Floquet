"""Training of the spatial-resolution study with a disjoint validation ensemble."""

from time import perf_counter

import numpy as np
import torch

from sanode.fields import field, n_parameters
from sanode.fit_tools import fingerprint
from sanode.galerkin import initial, solve
from sanode.io import csv_write, json_write
from sanode.monitored_fit import fit_segment, safe_prefix


def cases(c):
    for seed in c["seeds"][:1] if c["smoke"] else c["seeds"]:
        for d in reversed(c["dimensions"]):
            yield dict(seed=seed, d=d, model="sa", design="common")
        for model, design in [("time", "common"), ("sa", "adaptive")]:
            yield dict(seed=seed, d=c["control_d"], model=model, design=design)


def prepare(out, c):
    dim = max(c["dimensions"])
    pool = []
    meta = {}
    h = c["reference_h"]
    for split in ("train", "valid"):
        n = (32 if split == "train" else 8) if c["smoke"] else c["n_" + split]
        a = initial(n, dim, c[split + "_seed"])
        pool.append(a)
        for d in c["dimensions"]:
            t = perf_counter()
            # These are closed Galerkin solves at each order, not projections.
            y = solve(a[:, :d], c["steps"], c["dt"], h, c["viscosity"])
            sec = perf_counter() - t
            key = f"{split}_{d}"
            np.save(out / (key + ".npy"), y)
            meta[key] = dict(n=n, ic_sha=fingerprint(a[:, :d]), seconds=sec)
        print("Prepared", split, n, flush=True)
    a = np.concatenate(pool)
    assert len(np.unique(a[:, :8], axis=0)) == len(a)
    json_write(out / "data.json", meta)


def run(out, case, c):
    d = case["d"]

    def read(split):
        return torch.tensor(
            np.load(out.parent / f"{split}_{d}.npy"), dtype=torch.float32
        )

    train, valid = read("train"), read("valid")
    net = field(case["model"], d, c["width"], case["seed"])
    steps = c["steps"]
    rows = []
    start = 0
    while start < steps:
        end = min(start + c["fit_steps"], steps)
        segment = slice(start, end + 1)
        row = fit_segment(
            out / f"window_{len(rows):02d}",
            net,
            train[segment],
            valid[segment],
            case,
            c,
            start,
        )
        ts = perf_counter()
        if case["design"] == "adaptive":
            row.update(
                safe_prefix(net, train[start:], c["dt"], c["solver"], c["epsilon"])
            )
        else:
            row.update(span=end - start, accepted_peak=row["train_max"], scan_steps=0)
        row.update(stop=start + row["span"], search_seconds=perf_counter() - ts)
        rows.append(row)
        csv_write(out / "windows.csv", rows)
        if not row["span"]:
            break
        start = row["stop"]
    return dict(
        complete=start == steps,
        covered_steps=start,
        windows=len(rows),
        params_per_window=n_parameters(net),
        params=n_parameters(net) * len(rows),
        train_nfe=sum(r["train_nfe"] for r in rows),
        fit_seconds=sum(r["fit_seconds"] for r in rows),
        monitor_seconds=sum(r["monitor_seconds"] for r in rows),
        search_seconds=sum(r["search_seconds"] for r in rows),
    )
