"""W0: width sweep on a single window -- the epsilon ~ P^{-1/2} budget scaling.

Theorem 3.5's substance is the width budget, yet no other experiment varies
the width.  This run trains one window model per width on a fixed window of
the pendulum benchmark, with the same loss, activation, and integrator as the
MPC experiments, and reports the realized window error against the width.

Protocol: pendulum on the window [0, 1], the full P1 initial-condition grid,
widths P in {16, 32, 64, 128, 256}, three seeds each, 2000 epochs.  Reported
per width: the median over seeds of the realized sup error on the window, and
the log-log slope of that median against P, to compare with the -1/2 of
Theorem 2.1.

Outputs: results/<stage>/W0_width/{results.json, per_run.csv}.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_config, out_dir_for

from common.io_utils import write_manifest, write_results
from mpc.datasets_long import PRESETS, simulate
from mpc.mpc_trainer import barron_regularizer
from mpc.window_sanode import WindowSANODE

DEV = torch.device("cpu")


def train_window(width, t, u, epochs, seed, lr=3e-3, lr_step=500, lr_gamma=0.7,
                 fit_weight=100.0, lambda_reg=1e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = WindowSANODE(device=DEV, data_dim=u.shape[2], hidden_dim=width,
                         t_start=float(t[0]), t_end=float(t[-1]),
                         time_steps=len(t), non_linearity="relu")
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


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "W0_width")
    write_manifest(cfg, out)

    t_all, u_all, _ = simulate(PRESETS["pendulum_T10"])
    mask = t_all <= cfg["window_length"] + 1e-9
    t = t_all[mask].float()
    u = u_all[mask].float()
    print(f"[W0] window [0, {float(t[-1]):.1f}], {u.shape[1]} ICs, "
          f"{len(t)} time samples")

    rows = []
    for P in cfg["widths"]:
        for seed in range(cfg["n_seeds"]):
            err = train_window(P, t, u, cfg["epochs"], seed)
            rows.append(dict(width=P, seed=seed, err=err))
            print(f"[W0] P={P:4d} s{seed}: err={err:.4f}")

    with (out / "per_run.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["width", "seed", "err"])
        w.writeheader()
        w.writerows(rows)

    meds = {P: float(np.median([r["err"] for r in rows if r["width"] == P]))
            for P in cfg["widths"]}
    lp = np.log(np.array(cfg["widths"], float))
    le = np.log(np.array([meds[P] for P in cfg["widths"]]))
    slope, _ = np.polyfit(lp, le, 1)
    r = float(np.corrcoef(lp, le)[0, 1])
    res = {"medians": meds, "loglog_slope": float(slope), "corr": r}
    write_results(res, out)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
