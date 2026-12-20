"""Train the nominal clock models and vary only the deployment clock."""

import json

import numpy as np
import torch
from scipy.integrate import solve_ivp

from baselines.floquet.train import train_floquet
from baselines.systems import (
    find_limit_cycle_sl,
    find_limit_cycle_vdp,
    offset_ic,
    reference_trajectory,
    stuart_landau,
    van_der_pol,
)
from sanode.io import ROOT, csv_write
from sanode.periodic import evaluate
from sanode.periodic import prepare as prepare_reference


def protocol():
    return json.loads((ROOT / "configs/clock.json").read_text())


def cases(c):
    for name in ["stuart_landau", "van_der_pol"]:
        for encoding in ["periodic", "linear"]:
            for seed in range(1 if c["smoke"] else c["n_seeds"]):
                for cond in ["A", "B"]:
                    yield dict(
                        system=name,
                        encoding=encoding,
                        source="nominal",
                        condition=cond,
                        seed=seed,
                    )


def prepare(directory, c):
    prepare_reference(directory, protocol(), c["smoke"])


def system_parameters(name, c):
    if name == "stuart_landau":
        rhs = stuart_landau()
        T_hat, P0 = find_limit_cycle_sl()
        rho_star = c["rho_star_sl"]
    else:
        rhs = van_der_pol(0.5)
        T_hat, P0 = find_limit_cycle_vdp(0.5)
        rho_star = c["rho_star_vdp"]
    return rhs, T_hat, P0, rho_star


def fit(case, c):
    rhs, T_hat, P0, rho_star = system_parameters(case["system"], c)
    t_arr = np.linspace(0.0, T_hat, c["n_t_period"])
    u = reference_trajectory(rhs, P0, t_arr, rtol=1e-10, atol=1e-13)
    epochs = 2 if c["smoke"] else c["epochs"]
    res = train_floquet(
        device=torch.device("cpu"),
        train_t=torch.tensor(t_arr, dtype=torch.float32),
        train_u=torch.tensor(u, dtype=torch.float32).unsqueeze(1),
        T_hat=T_hat,
        condition=case["condition"],
        rho_star=rho_star,
        mu_stab=c["mu_stab"],
        hidden_dim=c["hidden_dim"],
        epochs=epochs,
        seed=case["seed"],
        encoding=case["encoding"],
        log_every=max(1, epochs // 2),
    )
    return res["model"]


def phase_sweep(model, rhs, Gamma, T_hat, x0, n_periods, fracs=(0.0, 0.5)):
    """Compare synchronous error and distance to the target orbit."""
    ts = np.linspace(0.0, n_periods * T_hat, n_periods * 200 + 1)
    truth = solve_ivp(
        rhs, (0.0, n_periods * T_hat), x0, t_eval=ts, rtol=1e-11, atol=1e-13
    ).y.T
    out = []
    for fr in fracs:
        with torch.no_grad():
            sol = model.integrate(
                torch.tensor(x0[None, :], dtype=torch.float32),
                torch.tensor(fr * T_hat + ts, dtype=torch.float32),
            )[:, 0, :].numpy()
        err = np.linalg.norm(sol - truth, axis=1)
        dG = np.linalg.norm(Gamma[None, :, :] - sol[:, None, :], axis=2).min(axis=1)
        out.append(
            dict(
                phase_frac=fr,
                sup_err=float(err.max()),
                final_err=float(err[-1]),
                final_dist_gamma=float(dG[-1]),
                sup_dist_gamma_last_period=float(dG[-200:].max()),
            )
        )
    return out


def run(out, case, c):
    model = fit(case, c)
    state = model.state_dict()
    torch.save(state, out / "model.pt")
    d = protocol()
    smoke = c["smoke"]
    with np.load(out.parent / (case["system"] + ".npz")) as data:
        ref = dict(data)
    if (
        case["encoding"] == "periodic"
        and case["seed"] == 0
        and case["condition"] == "B"
    ):
        rhs, T_hat, P0, _ = system_parameters(case["system"], c)
        theta = np.linspace(0, T_hat, 801)
        orbit = solve_ivp(rhs, (0, T_hat), P0, t_eval=theta, rtol=1e-12, atol=1e-14)
        if not orbit.success:
            raise ArithmeticError("Target orbit integration failed")
        x0 = offset_ic(rhs, P0, d["ic_offset"])
        csv_write(
            out / "launch.csv",
            phase_sweep(
                model, rhs, orbit.y.T, T_hat, x0, 1 if smoke else c["launch_periods"]
            ),
        )
    shifts = [0]
    if case["encoding"] == "periodic":
        shifts = [0, 1] if smoke else d["frozen_percent"]
    scores = []
    for percent in shifts:
        row, trace = evaluate(state, dict(case, percent=percent), ref, d, smoke)
        scores.append(row)
        np.savez_compressed(out / f"clock_{percent:+g}.npz", **trace)
    csv_write(out / "scores.csv", scores)
    return dict(
        clock_count=len(scores),
        closed_count=sum(s["closed"] for s in scores),
        escaped_count=sum(s["escaped"] for s in scores),
    )
