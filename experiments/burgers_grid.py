"""Post-score time-integration check on a systematic subset of frozen 32D trials."""

from __future__ import annotations

import json

import numpy as np

from sanode.double_flow import Exported, adaptive_path, advance
from sanode.io import ROOT, csv_write, digest, json_write


def cases(c):
    if c["smoke"] or c["split"] != "blind" or c["mode"] != "data":
        raise ValueError("This diagnostic requires the original held-out readout")
    spec = json.loads((ROOT / "configs/burgers_fit.json").read_text())
    for seed in spec["seeds"]:
        for ic in c["indices"]:
            yield dict(seed=seed, ic=ic)


def prepare(directory, c):
    checks = {}
    for name in c["parents"]:
        src = directory.parent / name
        record = json.loads((src / "completion.json").read_text())
        if record["failed"]:
            raise ValueError("Incomplete source")
        for path, h in record["files"].items():
            if digest(src / path) != h:
                raise ArithmeticError(path)
        checks[name] = digest(src / "completion.json")
    json_write(directory / "parent_checksums.json", checks)


def run(out, case, c):
    root = out.parent.parent
    train = root / "burgers_fit"
    scores = root / "burgers_score"
    reference = root / "holdout"
    ic = case["ic"]
    t = json.loads((train / "manifest.json").read_text())
    s = json.loads((scores / "manifest.json").read_text())
    h = json.loads((reference / "manifest.json").read_text())
    spec = dict(model="sa", design="common", seed=case["seed"], d=c["d"])
    i = t["cases"].index(spec)
    j = s["cases"].index(dict(group="burgers_fit", index=i, **spec))

    def data(d):
        n = h["cases"].index(dict(task="burgers", d=d))
        return np.load(reference / f"{n:03d}/truth.npy", mmap_mode="r")[:, ic]

    low = data(c["d"])
    high = data(c["high_d"])
    dt = c["step"]
    if dt != t["config"]["dt"]:
        raise ArithmeticError("Output interval")
    with np.load(scores / f"{j:03d}/trajectories.npz") as f:
        cuts = f["cuts"].tolist()
        original = f["data"][:, ic]
    if cuts != [0, 20, 40, 60, 80, 100]:
        raise ArithmeticError("Diagnostic requires identical common cuts")
    settings = [("rk4_" + str(k), k, None) for k in c["substeps"]]
    settings += [("dop853_" + str(i + 1), None, tol) for i, tol in enumerate(c["rtol"])]
    y = {key: [low[:1]] for key, _, _ in settings}
    records = []
    for n, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        path = train / f"{i:03d}/window_{n:02d}/best.npz"
        with np.load(path) as arrays:
            field = Exported(arrays)
        for key, sub, tol in settings:
            if tol is not None:
                z, nfe = adaptive_path(field, low[a], 0.0, dt, b - a, rtol=tol)
            else:
                z = advance(field, low[a], 0.0, dt, b - a, sub)
                nfe = 4 * sub * (b - a)
            if not np.isfinite(z).all():
                raise ArithmeticError(key)
            y[key].append(z)
            records.append(
                dict(
                    window=n,
                    start=a,
                    stop=b,
                    solver=key,
                    nfe=nfe,
                    weight_sha=digest(path),
                )
            )
    paths = {k: np.concatenate(v) for k, v in y.items()}
    for path in paths.values():
        np.testing.assert_array_equal(path[0], low[0])
    initial_match = np.linalg.norm(paths["rk4_1"] - original, axis=1).max()
    if initial_match > 1.0e-10:
        raise ArithmeticError("Batched and separate replay disagree")
    for row in records:
        a, b = row["start"] + 1, row["stop"] + 1
        z = paths[row["solver"]][a:b]
        delta = np.linalg.norm(z - paths["dop853_2"][a:b], axis=-1)
        total = np.sum((z - high[a:b, : c["d"]]) ** 2, axis=-1) + np.sum(
            high[a:b, c["d"] :] ** 2, axis=-1
        )
        row.update(
            peak_delta=delta.max(),
            sse_delta=np.sum(delta**2),
            sse_physical=np.sum(total),
            sse_closed=np.sum((z - low[a:b]) ** 2),
            sse_reference=np.sum(high[a:b] ** 2),
        )
    csv_write(out / "windows.csv", records)
    np.savez_compressed(out / "paths.npz", **paths)
    return dict(
        training_index=i,
        evaluation=j,
        initial_match=float(initial_match),
        initial_energy=float(np.sum(high[0] ** 2)),
        trajectories=len(paths),
    )
