"""Fitting and deployment are separate. No test trajectory enters partition selection."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .fields import euler, field, n_parameters
from .io import csv_write, peak_mib


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


@dataclass
class Chain:
    nets: list
    cuts: list
    rows: list
    cost: dict

    def save(self, out):
        csv_write(out / "windows.csv", self.rows)
        state = [
            {k: v.detach().numpy() for k, v in m.state_dict().items()}
            for m in self.nets
        ]
        np.savez_compressed(
            out / "weights.npz",
            cuts=np.array(self.cuts, dtype=np.int64),
            **{k: np.stack([s[k] for s in state]) for k in state[0]},
        )


def train(model, target, cfg, barron, blocks=1):
    dt = cfg["dt"]
    model.train()
    # Equal-sized blocks restart the learning-rate schedule and Adam moments
    # for monolithic and locally optimized fits alike.
    for _ in range(blocks):
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        for epoch in range(cfg["epochs"]):
            if epoch and epoch % cfg["lr_step"] == 0:
                for group in opt.param_groups:
                    group["lr"] *= cfg["lr_gamma"]
            opt.zero_grad(set_to_none=True)
            traj = euler(model, target[0], 0.0, dt, len(target) - 1)
            loss = (traj - target[1:]).square().mean() * cfg["loss_scale"]
            if barron:
                loss = loss + cfg["lambda_barron"] * model.barron()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            opt.step()
    model.eval()
    return float(loss.detach())


@torch.no_grad()
def scan(net, data, dt, epsilon, min_steps):
    """Include the first offending sample, matching the submitted left-limit convention.

    Return both its index and the accepted end; stop as soon as both are known.
    The minimum separation is an integer number of time steps.
    """
    x = data[0]
    crossing = None
    maximum = 0.0
    crossing_error = None
    for j in range(1, len(data)):
        x = x + dt * net(x, (j - 1) * dt)
        error = float(norm(x - data[j]).max())
        if not np.isfinite(error):
            raise FloatingPointError("Non-finite training-grid forecast")
        maximum = max(maximum, error)
        if crossing is None and error > epsilon:
            crossing = j
            crossing_error = error
        if crossing is not None and j >= min_steps:
            break
    if crossing is None:
        reason = "end"
    elif j > crossing:
        reason = "minimum"
    else:
        reason = "crossing"
    return j, crossing, crossing_error, maximum, reason


def uniform_cuts(steps, count):
    cuts = np.rint(np.linspace(0, steps, count + 1)).astype(int)
    if np.min(np.diff(cuts)) < 1:
        raise ValueError("Too many windows for the observation grid")
    return cuts.tolist()


def fit(
    data, model, seed, cfg, design, fit_horizon, epsilon, common_count=1, barron=False
):
    """Time is represented in grid indices. The training horizon need not equal the accepted length."""
    steps, d = len(data) - 1, data.shape[-1]
    dt = cfg["dt"]
    h = int(round(fit_horizon / dt))
    if design not in {"mono", "common", "adaptive"} or h < 1:
        raise ValueError("Invalid design or training length")
    if barron and model != "sa":
        raise ValueError("The original branch penalty is only defined for SA")
    blocks = common_count if design == "mono" else 1
    fixed = uniform_cuts(steps, common_count) if design == "common" else [0, steps]
    cuts = [0]
    rows = []
    nets = []
    t0 = perf_counter()
    net = field(model, d, cfg["width"], seed)
    t_init = perf_counter() - t0
    while cuts[-1] < steps:
        start = cuts[-1]
        fit_end = steps if design == "mono" else min(start + h, steps)
        t0 = perf_counter()
        loss = train(net, data[start : fit_end + 1], cfg, barron, blocks)
        fit_seconds = perf_counter() - t0
        search = 0.0
        first = None
        cross_err = None
        if design == "adaptive":
            t0 = perf_counter()
            span, first, cross_err, peak, reason = scan(
                net, data[start:], dt, epsilon, cfg["min_steps"]
            )
            stop = start + span
            search = perf_counter() - t0
        else:
            stop = fixed[len(cuts)]
            reason = design
            with torch.no_grad():
                pred = euler(net, data[start], 0.0, dt, stop - start)
                peak = float(norm(pred - data[start + 1 : stop + 1]).max())
        updates = cfg["epochs"] * blocks
        rows.append(
            dict(
                index=len(nets),
                start=start,
                stop=stop,
                fit_end=fit_end,
                duration=(stop - start) * dt,
                reason=reason,
                first_crossing=None if first is None else first + start,
                first_error=cross_err,
                train_peak=peak,
                last_objective=loss,
                updates=updates,
                fit_nfe=updates * (fit_end - start),
                search_nfe=stop - start if design == "adaptive" else 0,
                fit_seconds=fit_seconds,
                search_seconds=search,
            )
        )
        nets.append(copy.deepcopy(net).eval().requires_grad_(False))
        cuts.append(stop)
        if len(rows) % 20 == 0:
            print(
                f"  {design} {model} seed {seed}: {len(rows)} windows, step {stop}/{steps}",
                flush=True,
            )

    def total(key):
        return sum(r[key] for r in rows)

    per = n_parameters(net)
    costs = dict(
        n_windows=len(rows),
        params_per_window=per,
        params_total=per * len(rows),
        updates=total("updates"),
        fit_nfe=total("fit_nfe"),
        search_nfe=total("search_nfe"),
        init_seconds=t_init,
        fit_seconds=total("fit_seconds"),
        search_seconds=total("search_seconds"),
        peak_fit_mib=peak_mib(),
        coverage=cuts[-1] / steps,
        mesh=max(np.diff(cuts)) * dt,
        n_minimum=sum(r["reason"] == "minimum" for r in rows),
        n_at_floor=sum(r["stop"] - r["start"] == cfg["min_steps"] for r in rows[:-1]),
        n_crossed=sum(r["first_crossing"] is not None for r in rows),
        train_peak=max(r["train_peak"] for r in rows),
    )
    return Chain(nets, cuts, rows, costs)


@torch.no_grad()
def simulate(
    chain, data, dt, every, *, mono_cuts=None, noise_bound=0.0, seed=0, substeps=1
):
    """Return left limits, right states only at internal nodes and observation metadata.

    every=0 chains forecasts without observations. A monolithic field always
    uses absolute time, including immediately after an observation.
    """
    cuts = chain.cuts if mono_cuts is None else mono_cuts
    if mono_cuts is not None and len(chain.nets) != 1:
        raise ValueError("Expected a single global field")
    if cuts[0] != 0 or cuts[-1] != len(data) - 1 or min(np.diff(cuts)) < 1:
        raise ValueError("Incomplete or invalid sample coverage")
    x = data[0]
    parts = [x[None]]
    anchors = [0]
    right = []
    gen = torch.Generator().manual_seed(seed)
    t0 = perf_counter()
    for i, (left, right_idx) in enumerate(zip(cuts[:-1], cuts[1:])):
        if i and every and i % every == 0:
            x = data[left]
            if noise_bound:
                z = torch.randn(x.shape, generator=gen, dtype=x.dtype)
                x = x + noise_bound * z / norm(z)[:, None].clamp_min(1e-12)
            anchors.append(left)
        if i:
            right.append(x)
        net = chain.nets[0 if mono_cuts is not None else i]
        y = euler(
            net,
            x,
            left * dt if mono_cuts is not None else 0.0,
            dt,
            right_idx - left,
            substeps,
        )
        x = y[-1]
        parts.append(y)
    pred = torch.cat(parts, dim=0)
    elapsed = perf_counter() - t0
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Non-finite deployment: count the case as failed")
    err = norm(pred - data)
    if right:
        ii = cuts[1:-1]
        err[ii] = torch.maximum(err[ii], norm(torch.stack(right) - data[ii]))
    meta = dict(
        observations=len(anchors) - 1,
        max_gap=max(np.diff(anchors + [cuts[-1]])) * dt,
        deploy_nfe=(len(data) - 1) * substeps,
        deploy_seconds=elapsed,
        noise_bound=noise_bound,
    )
    return pred, err, meta


def summary(peak, terminal, epsilon):
    return dict(
        n=len(peak),
        median=float(np.median(peak)),
        p95=float(np.quantile(peak, 0.95)),
        maximum=float(np.max(peak)),
        pass_rate=float(np.mean(peak <= epsilon)),
        terminal_median=float(np.median(terminal)),
        terminal_max=float(np.max(terminal)),
    )
