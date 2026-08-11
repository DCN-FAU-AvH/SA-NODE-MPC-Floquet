"""P1: pendulum T=10, adaptive MPC vs monolithic baselines.

Tests the composite mechanism of Theorem 3.5 and exhibits the horizon
barrier on the monolithic baselines (matched compute budget).
"""

from __future__ import annotations

from _common import load_config, out_dir_for

import torch

from common.io_utils import write_manifest, write_results
from mpc.runner import run_experiment


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "P1_pendulum")
    write_manifest(cfg, out)

    res = run_experiment(
        preset="pendulum_T10",
        eps=cfg["eps"],
        out_dir=out,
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
        train_horizon_cap=cfg["train_horizon_cap"],
        seed=cfg["seed"],
        run_baselines=cfg["run_baselines"],
        device=torch.device("cpu"),
        grid_step=cfg["grid_step"],
        N_t_override=cfg["N_t"],
        log_every=cfg.get("log_every", 500),
    )

    write_results(
        {
            "num_windows": res.mpc_result.model.num_windows(),
            "switch_times": [
                float(t) for t in res.mpc_result.model.switch_times.detach().cpu()
            ],
            "mpc_err_Linfty": res.mpc_err_Linfty,
            "mpc_err_T": res.mpc_err_T,
            "mono_sa_err_Linfty": res.mono_sa_err_Linfty,
            "mono_node_err_Linfty": res.mono_node_err_Linfty,
            "mpc_total_params": res.mpc_result.model.total_parameters(),
            "per_window_params": res.mpc_result.model.per_window_parameters(),
            "wall_time_sec": res.total_wall_time_sec,
        },
        out,
    )
    print(f"[P1] N={res.mpc_result.model.num_windows()} "
          f"mpc={res.mpc_err_Linfty:.4f} sa={res.mono_sa_err_Linfty} "
          f"node={res.mono_node_err_Linfty}")


if __name__ == "__main__":
    main()
