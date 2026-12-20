"""Width scaling on one short interval and uncapped-horizon tolerance sweep."""

import numpy as np
import torch

from baselines.mpc.datasets_long import PRESETS, simulate
from baselines.mpc.mpc_trainer import barron_regularizer
from baselines.mpc.runner import fit_grid
from baselines.mpc.window_sanode import WindowSANODE
from sanode.io import csv_write

DEV = torch.device("cpu")


def train_window(
    width,
    t,
    u,
    epochs,
    seed,
    lr=3e-3,
    lr_step=500,
    lr_gamma=0.7,
    fit_weight=100.0,
    lambda_reg=1e-4,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = WindowSANODE(
        device=DEV,
        data_dim=u.shape[2],
        hidden_dim=width,
        t_start=float(t[0]),
        t_end=float(t[-1]),
        time_steps=len(t),
        non_linearity="relu",
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, lr_step, lr_gamma)
    mse = torch.nn.MSELoss()
    u0 = u[0]
    for _ in range(epochs):
        opt.zero_grad()
        traj = model.trajectory_global(u0, t, include_initial=True)
        loss = fit_weight * mse(traj, u) + lambda_reg * barron_regularizer(model)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        traj = model.trajectory_global(u0, t, include_initial=True)
        err = float((traj - u).norm(dim=2).max())
    return err


def cases(c):
    yield {"study": "width"}
    for eps in c["tolerance"]["eps_values"]:
        yield dict(study="tolerance", epsilon=eps)
        if c["smoke"]:
            break


def run(out, case, c):
    if case["study"] == "tolerance":
        cfg = dict(c["tolerance"], eps=case["epsilon"])
        if c["smoke"]:
            cfg.update(epochs_per_window=2, max_segments=2)
        return fit_grid(out, "pendulum_T10", cfg)
    cfg = c["width"]
    if c["smoke"]:
        cfg = dict(cfg, widths=cfg["widths"][:2], epochs=2, n_seeds=1)
    t_all, u_all, _ = simulate(PRESETS["pendulum_T10"])
    mask = t_all <= cfg["window_length"] + 1e-9
    t = t_all[mask].float()
    u = u_all[mask].float()
    print(
        f"[width] window [0, {float(t[-1]):.1f}], {u.shape[1]} ICs, {len(t)} time samples"
    )

    rows = []
    for P in cfg["widths"]:
        for seed in range(cfg["n_seeds"]):
            err = train_window(P, t, u, cfg["epochs"], seed)
            rows.append(dict(width=P, seed=seed, err=err))
            print(f"[width] P={P:4d} s{seed}: err={err:.4f}")

    csv_write(out / "per_run.csv", rows)
    meds = {
        P: float(np.median([r["err"] for r in rows if r["width"] == P]))
        for P in cfg["widths"]
    }
    lp = np.log(np.array(cfg["widths"], float))
    le = np.log(np.array([meds[P] for P in cfg["widths"]]))
    slope, _ = np.polyfit(lp, le, 1)
    r = float(np.corrcoef(lp, le)[0, 1])
    res = {"medians": meds, "loglog_slope": float(slope), "corr": r}
    return res
