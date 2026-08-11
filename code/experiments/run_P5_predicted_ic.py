"""P5: predicted-IC deployment of the archived P1 pendulum composite.

Zero-training illustration of Proposition 3.7.  The archived P1 run
trained one window model per adaptive window and evaluated the composite
in data-IC mode, restarting every window from the true state.  Here the
same trained windows are chained without any reset: window k+1 starts
from the state *predicted* by window k.  Proposition 3.7 bounds the
resulting error by the partition-adapted geometric sum (3.10), which is
exponential in the horizon; the experiment shows the drift that the data
reset removes.

Inputs (all reused, nothing is trained):
  results/full/P1_pendulum/checkpoints/window_*.pt
  results/full/P1_pendulum/trajectories.npz   (t grid, truth, data-IC run)
  results/full/P1_pendulum/err_series.csv     (for cross-checks)

Outputs:
  results/<stage>/P5_predicted_ic/{results.json, err_series.csv, manifest.json}
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from _common import load_config, out_dir_for

from common.io_utils import write_manifest, write_results
from mpc.window_sanode import WindowSANODE

GRID_DT = 0.1  # sampling step of the archived P1 run


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "P5_predicted_ic")
    write_manifest(cfg, out)
    dev = torch.device("cpu")

    src = Path("results") / cfg["source_stage"] / "P1_pendulum"
    data = np.load(src / "trajectories.npz")
    t = data["t"]                      # (N_t,)
    u_true = data["u_true"]            # (N_t, N_ic, d)
    u_data_ic = data["u_pred"]         # (N_t, N_ic, d), data-IC composite

    ckpts = sorted((src / "checkpoints").glob("window_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints under {src}")

    # ---- chain the trained windows from predicted initial conditions ----
    x = torch.tensor(u_true[0], dtype=torch.float32, device=dev)  # (N_ic, d)
    pred = [x.clone()]
    for path in ckpts:
        blob = torch.load(path, map_location=dev, weights_only=True)
        t0, t1 = float(blob["t_start"]), float(blob["t_end"])
        i0 = int(round(t0 / GRID_DT))
        i1 = int(round(t1 / GRID_DT))
        n_local = i1 - i0 + 1
        model = WindowSANODE(
            device=dev, data_dim=u_true.shape[2],
            hidden_dim=cfg["hidden_dim"], t_start=t0, t_end=t1,
            time_steps=n_local, non_linearity="relu",
        )
        model.load_state_dict(blob["state_dict"])
        model.eval()
        with torch.no_grad():
            times = torch.tensor(t[i0:i1 + 1], dtype=torch.float32)
            traj = model.trajectory_global(x, times, include_initial=True)
        pred.extend(list(traj[1:]))
        x = traj[-1].clone()           # the handover: predicted, not true
    u_pred_ic = torch.stack(pred).numpy()          # (N_t, N_ic, d)
    assert u_pred_ic.shape == u_true.shape, (u_pred_ic.shape, u_true.shape)

    # ---- sup-over-IC error series for both deployment modes ----
    def sup_err(u):
        return np.linalg.norm(u - u_true, axis=2).max(axis=1)

    e_pred = sup_err(u_pred_ic)
    e_data = sup_err(u_data_ic)

    with (out / "err_series.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "pred_ic_err", "data_ic_err"])
        for row in zip(t, e_pred, e_data):
            w.writerow([f"{v:.10g}" for v in row])
    np.savez(out / "trajectories.npz", t=t, u_pred_ic=u_pred_ic)

    res = {
        "num_windows": len(ckpts),
        "eps": cfg["eps"],
        "pred_ic_sup_err": float(e_pred.max()),
        "pred_ic_final_err": float(e_pred[-1]),
        "data_ic_sup_err": float(e_data.max()),
        "pred_over_eps": float(e_pred.max() / cfg["eps"]),
        "pred_over_data": float(e_pred.max() / e_data.max()),
        "source": str(src),
    }
    write_results(res, out)
    print(f"[P5] predicted-IC sup err = {res['pred_ic_sup_err']:.4f} "
          f"({res['pred_over_eps']:.1f}x eps), "
          f"data-IC sup err = {res['data_ic_sup_err']:.4f}")


if __name__ == "__main__":
    main()
