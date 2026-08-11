"""P2: window count N versus horizon T (pendulum, fixed eps).

The new experiment that directly tests the linear-in-T budget claim of
Theorem 3.5: for fixed accuracy eps and fixed per-window budget, the
adaptive window count N should grow linearly in T.  Time resolution
(dt = 0.1) and the 5x5 initial-condition grid are held fixed across T.
"""

from __future__ import annotations

import numpy as np
import torch

from _common import load_config, out_dir_for

from common.io_utils import write_csv, write_manifest, write_results
from mpc.runner import run_experiment


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "P2_NvsT")
    write_manifest(cfg, out)

    rows = []
    for T in cfg["T_values"]:
        preset = f"pendulum_T{int(T)}"
        n_t = int(round(10 * T)) + 1        # dt = 0.1 for every horizon
        sub = out / f"T{int(T)}"
        res = run_experiment(
            preset=preset,
            eps=cfg["eps"],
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
            train_horizon_cap=cfg["train_horizon_cap"],
            seed=cfg["seed"],
            run_baselines=False,
            device=torch.device("cpu"),
            grid_step=cfg["grid_step"],
            N_t_override=n_t,
            log_every=cfg.get("log_every", 1000),
        )
        N = res.mpc_result.model.num_windows()
        rows.append(
            {
                "T": float(T),
                "N": N,
                "mpc_err_Linfty": res.mpc_err_Linfty,
                "total_params": res.mpc_result.model.total_parameters(),
                "wall_time_sec": res.total_wall_time_sec,
            }
        )
        print(f"[P2] T={T}: N={N} err={res.mpc_err_Linfty:.4f}")

    write_csv(rows, out / "N_vs_T.csv")

    Ts = np.array([r["T"] for r in rows], dtype=float)
    Ns = np.array([r["N"] for r in rows], dtype=float)
    slope, intercept = np.polyfit(Ts, Ns, 1)
    corr = float(np.corrcoef(Ts, Ns)[0, 1]) if len(Ts) > 2 else float("nan")
    write_results(
        {
            "rows": rows,
            "fit_slope": float(slope),
            "fit_intercept": float(intercept),
            "pearson_r": corr,
        },
        out,
    )
    print(f"[P2] N(T) fit: N = {slope:.3f} T + {intercept:.3f}  (r={corr:.4f})")


if __name__ == "__main__":
    main()
