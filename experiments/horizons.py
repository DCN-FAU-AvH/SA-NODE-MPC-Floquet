"""Separate safeguarded pendulum fits for the horizon sweep."""

import numpy as np
import torch

from sanode.odes import energy, initial_grid, reference
from sanode.windows import fit, simulate


def cases(cfg):
    smoke = cfg["smoke"]
    seeds = cfg["windows"]["seeds"]
    b = cfg["sweep"]
    for t in [5] if smoke else reversed(b["horizons"]):
        for seed in seeds[:1] if smoke else seeds:
            yield dict(horizon=t, seed=seed, min_steps=cfg["windows"]["min_steps"])
        if t in b["check_horizons"] or smoke:
            yield dict(horizon=t, seed=b["check_seed"], min_steps=b["check_min_steps"])


def run(out, case, cfg):
    smoke = cfg["smoke"]
    b = cfg["sweep"]
    c = dict(cfg["windows"], min_steps=case["min_steps"])
    if smoke:
        c["epochs"] = 2
    dt = c["dt"]
    t = case["horizon"]
    ref = reference("pendulum", initial_grid(2), round(t / dt), dt)
    drift = float(np.max(np.abs(energy(ref) - energy(ref[0]))))
    if drift > 1e-8:
        raise ArithmeticError("Reference energy drift")
    data = torch.tensor(ref, dtype=torch.float32)
    chain = fit(
        data,
        "sa",
        case["seed"],
        c,
        "adaptive",
        b["fit_horizon"],
        b["epsilon"],
        barron=True,
    )
    chain.save(out)
    y, e, meta = simulate(chain, data, dt, 1)
    if abs(float(e.max()) - chain.cost["train_peak"]) > 1e-6:
        raise AssertionError("The segment statistic does not match replay")
    log = dict(
        **case,
        **chain.cost,
        **meta,
        energy_drift=drift,
        epsilon=b["epsilon"],
        passes=bool(e.max() <= b["epsilon"]),
        n_over_t=len(chain.nets) / t,
        fraction_at_floor=chain.cost["n_at_floor"] / max(1, len(chain.nets) - 1),
    )
    traces = {"peak_by_time": e.max(dim=1).values.numpy()}
    if t in b["check_horizons"] or smoke:
        half, he, _ = simulate(chain, data, dt, 1, substeps=2)
        log.update(
            half_step_peak=float(he.max()),
            half_step_diff=float((half - y).norm(dim=-1).max()),
        )
        traces["half_by_time"] = he.max(dim=1).values.numpy()
    np.savez_compressed(out / "errors.npz", **traces)
    return log
