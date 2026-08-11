"""P3: window count N versus tolerance eps (pendulum T=10).

Reproduces the eps-sensitivity study: each window trains on the full
remaining horizon (no cap), max_segments = 15 so the budget-saturation
regime is visible at small eps.
"""

from __future__ import annotations

import torch

from _common import load_config, out_dir_for

from common.io_utils import write_csv, write_manifest, write_results
from mpc.runner import run_experiment


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "P3_eps_sweep")
    write_manifest(cfg, out)

    rows = []
    for eps in cfg["eps_values"]:
        sub = out / f"eps{eps}"
        res = run_experiment(
            preset="pendulum_T10",
            eps=float(eps),
            out_dir=sub,
            hidden_dim=cfg["hidden_dim"],
            max_epochs_per_window=cfg["epochs_per_window"],
            lr=cfg["lr"],
            lr_step_size=cfg["lr_step_size"],
            lr_gamma=cfg["lr_gamma"],
            fit_weight=cfg["fit_weight"],
            lambda_reg=cfg["lambda_reg"],
            warm_start=True,
            min_window_steps=cfg["min_window_steps"],
            max_segments=cfg["max_segments"],
            train_horizon_cap=None,          # full remaining horizon
            seed=cfg["seed"],
            run_baselines=False,
            device=torch.device("cpu"),
            grid_step=cfg["grid_step"],
            N_t_override=cfg["N_t"],
            log_every=cfg.get("log_every", 2000),
        )
        N = res.mpc_result.model.num_windows()
        rows.append(
            {
                "eps": float(eps),
                "N": N,
                "mpc_err_Linfty": res.mpc_err_Linfty,
                "wall_time_sec": res.total_wall_time_sec,
            }
        )
        print(f"[P3] eps={eps}: N={N}")

    write_csv(rows, out / "N_vs_eps.csv")
    write_results({"rows": rows, "max_segments": cfg["max_segments"]}, out)


if __name__ == "__main__":
    main()
