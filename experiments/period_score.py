"""Frozen clock trials with independent finite differences and step refinements."""

from __future__ import annotations

import json

import numpy as np
import torch

from baselines.floquet.periodic_sanode import PeriodicSANODE
from sanode.fit_tools import restore
from sanode.io import ROOT, csv_read, csv_write, digest, json_write
from sanode.periodic import Drive, evaluate
from sanode.periodic import prepare as make_reference
from sanode.refit import pack, phase, trajectory
from sanode.return_map import finite_return, truth


def config():
    return json.loads((ROOT / "configs/clock.json").read_text())


def cases(c):
    if c["smoke"]:
        raise ValueError("This scoring stage requires complete frozen checkpoints")
    d = config()
    j = 0
    for seed in d["refit_seeds"]:
        for shift in d["refit_percent"]:
            for arm in ["A", "B"]:
                yield dict(
                    system="van_der_pol",
                    encoding="periodic",
                    seed=seed,
                    percent=shift,
                    condition=arm,
                    source="paired",
                    pair=j,
                )
            j += 1


def prepare(directory, c):
    d = config()
    parent = directory.parent / c["parent"]
    meta = json.loads((parent / "completion.json").read_text())
    if meta["failed"]:
        raise ArithmeticError("Incomplete fit")
    for path, sha in meta["files"].items():
        if digest(parent / path) != sha:
            raise ArithmeticError(path)
    make_reference(directory, d, False, refits=True)
    y = truth("van_der_pol", d["frozen_periods"], c["mesh_ratio"] * d["eval_steps"])
    np.save(directory / "truth_fine.npy", y)
    with np.load(directory / "van_der_pol.npz") as ref:
        delta = float(
            np.max(
                np.linalg.norm(
                    y[:: c["mesh_ratio"]] - ref["truth"][: len(y[:: c["mesh_ratio"]])],
                    axis=-1,
                )
            )
        )
        if delta > 1e-6:
            raise ArithmeticError(f"Truth grid mismatch {delta}")
    json_write(
        directory / "reference_check.json",
        dict(
            parent=digest(parent / "completion.json"),
            independent=digest(ROOT / "sanode/return_map.py"),
            target_delta=delta,
        ),
    )


@torch.no_grad()
def selection_check(file, case, y, t):
    period = t * (1 + case["percent"] / 100)
    n = y.shape[1] - 1
    model = restore(
        file,
        PeriodicSANODE(
            device=torch.device("cpu"),
            hidden_dim=64,
            T_hat=period,
            time_steps_per_period=n + 1,
            encoding="periodic",
        ),
    )
    phi = phase(torch.linspace(0, t, 2 * n + 1), period)
    err = torch.stack([trajectory(pack(model), a[0], phi, t / n) - a for a in y])
    sq = err[:, 1:].double().square().sum(-1)
    return dict(
        train_rms=float(sq[0].mean().sqrt()), valid_rms=float(sq[1:].mean().sqrt())
    )


def run(out, case, c):
    d = config()
    parent = out.parent.parent / c["parent"]
    pair = parent / f"{case['pair']:03d}"
    stats = json.loads((pair / "metrics.json").read_text())
    if stats["case"] != {k: case[k] for k in ("seed", "percent")}:
        raise ArithmeticError("Incorrect pairing")
    arm = pair / case["condition"]
    record = json.loads((arm / "record.json").read_text())
    with np.load(parent / "selection.npz") as data:
        y = torch.tensor(data["y"], dtype=torch.float32)
    ref = dict(np.load(out.parent / "van_der_pol.npz"))
    fine = np.load(out.parent / "truth_fine.npy", mmap_mode="r")
    curve = {int(r["step"]): r for r in csv_read(arm / "curve.csv")}
    choices = dict(
        valid=record["chosen"],
        train=record["best_fit_at"],
        last=record["steps"],
        step_1500=1500,
    )
    for k in ("train", "valid"):
        if choices[k] != min(curve, key=lambda s: float(curve[s][k + "_rms"])):
            raise ArithmeticError("Selection mismatch")
    cache = {}
    rows = []
    for label in c["selectors"]:
        step = choices[label]
        f = arm / (label + ".npz")
        observed = selection_check(f, case, y, float(ref["period"]))
        diff = max(abs(v - float(curve[step][k])) for k, v in observed.items())
        if diff > 2.0e-5:
            raise ArithmeticError(f"Post-update scores differ by {diff}")
        if step not in cache:
            state = dict(np.load(f))
            row, trace = evaluate(state, case, ref, d, False)
            row["fd_status"] = "unresolved"
            if row["closed"]:
                try:
                    row.update(**finite_return(state, row))
                    row["fd_status"] = "computed"
                except ValueError as exc:
                    row["fd_status"] = str(exc)
            else:
                row["stable"] = None
            drive = Drive(state, "periodic", row["model_period"])
            resolution = d["eval_steps"] * c["mesh_ratio"]
            path, escape = drive.rollout(
                ref["x0"], row["physical_period"], d["frozen_periods"], resolution
            )
            err = np.linalg.norm(path - fine[: len(path)], axis=1)
            aligned = path[::resolution]
            n = min(len(aligned), len(trace["trajectory"]))
            jump = float(
                np.linalg.norm(aligned[:n] - trace["trajectory"][:n], axis=-1).max()
            )
            row.update(
                fine_escape=escape,
                section_delta=jump,
                escape_disagreement=escape != row["escaped"],
            )
            coarse, exit_again = drive.rollout(
                ref["x0"], row["physical_period"], d["frozen_periods"], d["eval_steps"]
            )
            if exit_again != row["escaped"]:
                raise ArithmeticError("Inconsistent coarse rollout")
            common = path[:: c["mesh_ratio"]]
            m = min(len(coarse), len(common))
            row["shared_state_delta"] = float(
                np.max(np.linalg.norm(common[:m] - coarse[:m], axis=-1))
            )
            row["shared_error_delta"] = float(
                np.max(np.abs(err[:: c["mesh_ratio"]][:m] - trace["error"][:m]))
            )
            row["fine_min_radius"] = float(np.min(np.linalg.norm(path, axis=-1)))
            row["fine_phase_valid"] = row["fine_min_radius"] > 1e-7
            row["resolution_alert"] = None
            if not escape and not row["escaped"]:
                row.update(
                    peak_fine=err.max(),
                    peak_delta=abs(err.max() - row["peak"]),
                    sampling_delta=err.max() - err[:: c["mesh_ratio"]].max(),
                    end_delta=abs(err[-1] - row["end"]),
                )
                row["resolution_alert"] = row["peak_delta"] > c["peak_tol"]
                if row["fine_phase_valid"] and row["phase_valid"]:

                    def turns(x):
                        return np.unwrap(np.arctan2(-x[:, 1], x[:, 0])) / (2 * np.pi)

                    drift = turns(path) - turns(fine)
                    row["phase_fine"] = float(drift[-1])
                    row["phase_delta"] = abs(drift[-1] - row["phase_cycles"])
                    row["shared_phase_delta"] = float(
                        np.max(abs(drift[:: c["mesh_ratio"]] - trace["phase"]))
                    )
            row["return_verified"] = bool(
                row["closed"]
                and row["fd_status"] == "computed"
                and row["fd_rho_delta"] <= c["return_tol"]
                and row["fd_det_delta"] <= c["return_tol"]
                and row["independent_closure"] <= c["closure_tol"]
                and row["det_residual"] <= c["closure_tol"]
                and row["rho_refinement"] <= c["return_tol"]
            )
            row["deployment_complete"] = not (escape or row["escaped"])
            row["phase_verified"] = bool(
                row["deployment_complete"]
                and "shared_phase_delta" in row
                and row["shared_phase_delta"] <= c["return_tol"]
            )
            row["mesh_alert"] = bool(
                not row["return_verified"]
                or not row["phase_verified"]
                or row["escape_disagreement"]
                or row["shared_state_delta"] > c["return_tol"]
                or row["shared_error_delta"] > c["return_tol"]
            )
            cache[step] = (row, trace, state)
        row, trace, state = cache[step]
        with np.load(f) as check:
            if not all(np.array_equal(state[k], check[k]) for k in state):
                raise ArithmeticError("Weight mismatch")
        if label == c["primary"]:
            np.savez_compressed(out / "trace.npz", **trace)
        rows.append(
            dict(
                **row,
                **observed,
                selector=label,
                step=step,
                selection_delta=diff,
                weight_sha=digest(f),
                total_updates=record["steps"],
            )
        )
    csv_write(out / "scores.csv", rows)
    return dict(
        unique_steps=sorted(cache),
        evaluations=len(rows),
        n_alerts=sum(r["mesh_alert"] for r in rows),
        n_escaped=sum(r["escaped"] for r in rows),
    )
