"""Training independent of final scoring. Every curve entry is post-update."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from .fit_tools import batches, fingerprint, measure, restore, save_model, trajectory
from .io import csv_write, json_write


def saturation(rows, metric, interval, limit):
    """Two successive historical-best improvements. A budget diagnostic only."""
    end = rows[-1]["step"]
    if end <= 2 * interval:
        return {"gain1": None, "gain2": None, "flat": False}
    v = [
        min(r[metric] for r in rows if r["step"] <= last)
        for last in [end - 2 * interval, end - interval, end]
    ]
    gains = [(a - b) / max(a, 1e-12) for a, b in zip(v[:-1], v[1:])]
    return dict(gain1=gains[0], gain2=gains[1], flat=max(gains) < limit)


def fit_segment(out, net, train, valid, case, cfg, start):
    """Optimize one local IVP. The optimizer restarts only on a new field.

    Batch-stream keys use physical start indices so two models on identical
    partitions see the same training examples. Held-out tests are absent.
    """
    out.mkdir()
    dt = cfg["dt"]
    steps = len(train) - 1
    solver = cfg["solver"]
    n = len(train[0])
    batch = min(cfg["batch"], n)
    rng = cfg["batch_seed"] + 100000 * case["seed"] + start
    stream = batches(n, batch, rng)
    steps_max = cfg["updates"] if not cfg["smoke"] else 3
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    rows = []
    tr_time = monitor = 0.0
    best = float("inf")
    count_clipped = 0
    begin = perf_counter()
    for i in range(1, steps_max + 1):
        if i > 1 and (i - 1) % cfg["lr_step"] == 0:
            opt.param_groups[0]["lr"] *= cfg["lr_gamma"]
        y = train[:, next(stream)]
        opt.zero_grad(set_to_none=True)
        path = trajectory(net, y[0], dt, steps, solver)
        objective = cfg["weight"] * (path - y[1:]).square().mean()
        if cfg["reg"]:
            objective = objective + cfg["reg"] * net.barron()
        if not torch.isfinite(objective):
            raise FloatingPointError(f"window {start} step {i}")
        objective.backward()
        gn = float(
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), cfg["clip"], error_if_nonfinite=True
            )
        )
        count_clipped += int(gn > cfg["clip"])
        opt.step()
        if i % cfg["check"] and i != steps_max and i not in cfg["save_steps"]:
            continue
        tr_time += perf_counter() - begin
        begin = perf_counter()
        train_rms, train_max = measure(net, train, dt, solver)
        valid_rms, valid_max = measure(net, valid, dt, solver)
        reg_val = float(net.barron().detach()) if cfg["reg"] else 0.0
        row = dict(
            step=i,
            train_rms=train_rms,
            valid_rms=valid_rms,
            train_max=train_max,
            valid_max=valid_max,
            objective=cfg["weight"] * train_rms**2 / train.shape[-1]
            + cfg["reg"] * reg_val,
            barron=reg_val,
            lr=opt.param_groups[0]["lr"],
            grad_pre=gn,
            clipped_cumulative=count_clipped,
            train_seconds=tr_time,
        )
        if valid_rms < best:
            best = valid_rms
            selected = row.copy()
            save_model(out / "best.npz", net)
        row.update(best_valid=best, best_step=selected["step"])
        rows.append(row)
        if i in cfg["save_steps"] or i == steps_max:
            print(
                out.parent.name,
                out.name,
                i,
                f"train={train_rms:.5g} val={valid_rms:.5g} best={best:.5g} t={tr_time:.1f}",
                flush=True,
            )
            save_model(out / f"step_{i}.npz", net)
            csv_write(out / "curve.csv", rows)
        monitor += perf_counter() - begin
        begin = perf_counter()
    restore(out / "best.npz", net)
    checks = {
        key + "_" + k: v
        for key in ["train", "valid"]
        for k, v in saturation(rows, key + "_rms", cfg["block"], cfg["plateau"]).items()
    }
    report = dict(
        start=start,
        fit_steps=steps,
        train_n=n,
        valid_n=valid.shape[1],
        batch=batch,
        batch_seed=rng,
        selected=selected["step"],
        train_rms=selected["train_rms"],
        valid_rms=best,
        train_max=selected["train_max"],
        valid_max=selected["valid_max"],
        last_valid=rows[-1]["valid_rms"],
        last_train=rows[-1]["train_rms"],
        data_sha=fingerprint(train[0].numpy()),
        clipped=count_clipped,
        updates=steps_max,
        fit_seconds=tr_time,
        monitor_seconds=monitor,
        train_nfe=(4 if solver == "rk4" else 1) * steps_max * steps,
        **checks,
    )
    json_write(out / "record.json", report)
    return report


@torch.no_grad()
def safe_prefix(net, train, dt, solver, epsilon, limit=None):
    """Return preceding sample on a strict crossing. Never skip a failed step.

    Error here is a maximum over the finite training ensemble only.
    """
    n = len(train) - 1 if limit is None else min(len(train) - 1, limit)
    x = train[0]
    largest = 0.0
    for i in range(n):
        x = trajectory(net, x, dt, 1, solver, start=i * dt)[0]
        e = float(torch.linalg.vector_norm(x - train[i + 1], dim=-1).max())
        if not np.isfinite(e):
            raise FloatingPointError("Non-finite training scan")
        if e > epsilon:
            return dict(
                span=i,
                crossing=i + 1,
                cross_error=e,
                accepted_peak=largest,
                scan_steps=i + 1,
            )
        largest = max(largest, e)
    return dict(
        span=n, crossing=None, cross_error=None, accepted_peak=largest, scan_steps=n
    )
