"""C1: head-to-head comparison on Van der Pol (mu = 0.5, 8 periods).

Route 1 (MPC):     Algorithm 3.1 on a single trajectory from x0 over
                   [0, 8 T_LC]; data-IC evaluation (true state injected at
                   each switch time); forward Euler integrator; tanh width 64.
Route 2 (Floquet): condition-B training on one period from the base point
                   P0; periodic time encoding; fully autonomous RK4
                   deployment; certificate rho_T on the learned orbit.

Both methods receive exactly one training trajectory.  The fit weight of
the MPC loss is rescaled to 4.0 = 100/25 because the loss averages over one
trajectory instead of the 25-point initial-condition grid used in P1.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from _common import load_config, out_dir_for

from common.io_utils import write_csv, write_manifest, write_results
from common.systems import find_limit_cycle_vdp, reference_trajectory, van_der_pol
from floquet.deploy import deploy_errors
from floquet.monodromy import monodromy
from floquet.train import train_floquet
from mpc.mpc_trainer import MPCTrainer, barron_regularizer, l1_regularizer
from run_F1_certification import offset_ic


class ClippedMPCTrainer(MPCTrainer):
    """MPCTrainer with gradient clipping and a NaN guard.

    Needed for single-trajectory training, where per-parameter gradients are
    large; identical to the trainer used in P1-P4 otherwise.
    """

    CLIP_NORM = 0.3

    def _train_window(self, window, t_slice_global, u_slice):
        t_local = t_slice_global - t_slice_global[0]
        u0 = u_slice[0]
        u_target = u_slice[1:]
        optimizer = torch.optim.Adam(window.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.lr_step_size, gamma=self.lr_gamma
        )
        mse = nn.MSELoss()
        last_loss = float("inf")
        best_loss = float("inf")
        best_state = {k: v.clone() for k, v in window.state_dict().items()}
        for epoch in range(self.max_epochs_per_window):
            traj = window.integrate(u0, eval_times=t_local)
            reg = (
                barron_regularizer(window) if self.reg == "barron"
                else l1_regularizer(window) if self.reg == "l1"
                else torch.tensor(0.0, device=self.device)
            )
            loss = self.fit_weight * mse(traj, u_target) + self.lambda_reg * reg
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(window.parameters(), self.CLIP_NORM)
            optimizer.step()
            scheduler.step()
            val = float(loss.item())
            if not np.isfinite(val):
                window.load_state_dict(best_state)
                last_loss = best_loss
                break
            last_loss = val
            if val < best_loss:
                best_loss = val
                best_state = {k: v.clone() for k, v in window.state_dict().items()}
            if (epoch + 1) % self.log_every == 0:
                print(f"    [win {window.t_start:.2f}-{window.t_end:.2f}] "
                      f"ep {epoch+1}/{self.max_epochs_per_window} "
                      f"loss={val:.3e}", flush=True)
        return last_loss, self.max_epochs_per_window


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "C1_head2head")
    write_manifest(cfg, out)
    dev = torch.device("cpu")
    mu = 0.5

    T_lc, P0 = find_limit_cycle_vdp(mu)
    rhs = van_der_pol(mu)
    x0 = offset_ic(rhs, P0, cfg["ic_offset"])
    K = cfg["n_periods"]
    n_t_per = cfg["n_t_period"]
    N_t = K * (n_t_per - 1) + 1
    T_total = K * T_lc
    print(f"[C1] T_LC={T_lc:.4f}  T={T_total:.2f}  x0 offset={cfg['ic_offset']}")

    # single reference trajectory from x0 (training data AND evaluation truth)
    t_full = np.linspace(0.0, T_total, N_t)
    truth = reference_trajectory(rhs, x0, t_full, rtol=1e-11, atol=1e-13)
    data_t = torch.tensor(t_full, dtype=torch.float32)
    data_u = torch.tensor(truth, dtype=torch.float32).unsqueeze(1)

    # ---------------- Route 1: MPC ------------------------------------- #
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    t0 = time.time()
    trainer = ClippedMPCTrainer(
        device=dev, data_t=data_t, data_u=data_u,
        hidden_dim=cfg["hidden_dim"], eps=cfg["eps"],
        non_linearity="tanh",
        lr=cfg["lr"], lr_step_size=cfg["lr_step_size"], lr_gamma=cfg["lr_gamma"],
        lambda_reg=cfg["lambda_reg"], fit_weight=cfg["mpc_fit_weight"],
        warm_start=True, max_epochs_per_window=cfg["epochs_mpc"],
        train_horizon_cap=cfg["train_horizon_cap"],
        max_segments=K + 5, seed=cfg["seed"],
        log_every=cfg.get("log_every", 1000),
    )
    mpc_res = trainer.train()
    wall_mpc = time.time() - t0
    with torch.no_grad():
        mpc_pred = mpc_res.model.trajectory_left_limit(data_t, data_u)
    mpc_np = mpc_pred.squeeze(1).numpy()
    mpc_err = np.linalg.norm(mpc_np - truth, axis=1)
    n_win = mpc_res.model.num_windows()
    print(f"[C1] MPC: {n_win} windows, sup={np.nanmax(mpc_err):.4f}, "
          f"wall={wall_mpc:.0f}s")

    # ---------------- Route 2: Floquet --------------------------------- #
    t_one = np.linspace(0.0, T_lc, n_t_per)
    orbit = reference_trajectory(rhs, P0, t_one, rtol=1e-11, atol=1e-13)
    t0 = time.time()
    fl = train_floquet(
        device=dev,
        train_t=torch.tensor(t_one, dtype=torch.float32),
        train_u=torch.tensor(orbit, dtype=torch.float32).unsqueeze(1),
        T_hat=T_lc, condition="B", rho_star=cfg["rho_star"],
        mu_stab=cfg["mu_stab"], hidden_dim=cfg["hidden_dim"],
        epochs=cfg["epochs_floquet"], seed=cfg["seed"],
        log_every=max(1, cfg["epochs_floquet"] // 5),
    )
    wall_fl = time.time() - t0
    dep = deploy_errors(fl["model"], rhs, x0, K, n_pts_per_period=n_t_per)
    fl_mono = monodromy(fl["model"], P0)
    if fl_mono is not None:
        print(f"[C1] Floquet monodromy: lam_max={fl_mono['lam_max']:.4f} "
              f"lam_min={fl_mono['lam_min']:.4f} det={fl_mono['det_M']:.4g}",
              flush=True)
    print(f"[C1] Floquet: rho={fl['rho_final']}, sup={dep['sup_err']:.4f}, "
          f"wall={wall_fl:.0f}s")

    # ---------------- artefacts ---------------------------------------- #
    ckpt = out / "checkpoints"
    ckpt.mkdir(exist_ok=True)
    torch.save(mpc_res.model.state_dict(), ckpt / "mpc_composite.pt")
    torch.save(fl["model"].state_dict(), ckpt / "floquet.pt")
    strobe_idx = np.arange(K + 1) * (n_t_per - 1)
    write_csv(
        [
            {
                "t": float(t_full[i]),
                "mpc_err": float(mpc_err[i]),
                "floquet_err": float(dep["err"][i]),
            }
            for i in range(N_t)
        ],
        out / "err_series.csv",
    )
    from floquet.deploy import rollout

    fl_roll = rollout(fl["model"], x0, K, n_pts_per_period=n_t_per)
    np.savez_compressed(
        out / "trajectories.npz",
        t=t_full, truth=truth, mpc=mpc_np, floquet=fl_roll["x"],
        floquet_err=dep["err"], mpc_err=mpc_err,
        switch_times=np.asarray(
            [float(t) for t in mpc_res.model.switch_times.detach().cpu()]
        ),
        orbit=orbit,
    )

    write_results(
        {
            "T_lc": float(T_lc),
            "T_total": float(T_total),
            "mpc_num_windows": n_win,
            "mpc_sup_err": float(np.nanmax(mpc_err)),
            "mpc_final_err": float(mpc_err[-1]),
            "mpc_strobe_max": float(np.nanmax(mpc_err[strobe_idx])),
            "mpc_wall_sec": wall_mpc,
            "mpc_total_params": mpc_res.model.total_parameters(),
            "floquet_rho": fl["rho_final"],
            "floquet_lam_max": (fl_mono["lam_max"] if fl_mono else None),
            "floquet_lam_min": (fl_mono["lam_min"] if fl_mono else None),
            "floquet_det_M": (fl_mono["det_M"] if fl_mono else None),
            "floquet_sup_err": dep["sup_err"],
            "floquet_final_err": dep["final_err"],
            "floquet_wall_sec": wall_fl,
            "eps": cfg["eps"],
            "switch_times": [
                float(t) for t in mpc_res.model.switch_times.detach().cpu()
            ],
        },
        out,
    )


if __name__ == "__main__":
    main()
