"""F5: warm-started autonomous arm -- a positive-instance attempt for
Theorem 4.13 / Corollary 4.18.

F0 shows that autonomous training from scratch collapses to equilibria on
every seed (the saturation obstruction), so the central autonomous theorem
has no trained positive instance.  This run tests the cheapest repair: start
from a converged periodic-encoding model of F1 (condition B), transfer its
weights to the autonomous architecture, and fine-tune.  The transferred
model starts inside (or near) the basin of a closed learned orbit, which is
exactly what cold-started autonomous training never reaches.

Weight transfer.  The two branches share A_i (fc1) and W_i (fc3) verbatim.
The periodic bias branch is b_i(t) = B_i (sin, cos)(omega t) + c_i; the
autonomous bias is a constant.  Two init modes:
  mean:    constant := c_i          (the phase average of the bias branch,
                                     since E[phi] = 0 over one period; note
                                     this is not the averaged field f-bar,
                                     which averages outside the nonlinearity)
  phase0:  constant := c_i + B_i[:, 1]   (the field frozen at phase 0,
                                     where the locked orbit crosses p)

Per model the run reports the same chain as F0: rho_tilde, T_Theta,
lam_perp = rho(DP_Theta(x*)), the Cor 4.18(ii) gap, eps_tube, and the
stroboscopic drift against the phase-drift prediction.  A seed counts as a
positive instance when the relaxation closes (T_Theta finite), the orbit is
transversally stable (lam_perp < 1), and the surrogate is defined.

Outputs: results/<stage>/F5_warmstart/{results.json, per_seed.csv,
strobe_*.npy, checkpoints/}.

Usage:
    python experiments/run_F5_warmstart.py --config configs/smoke/F5.yaml
    python experiments/run_F5_warmstart.py --config configs/full/F5.yaml
(Requires the F1 checkpoints of the same stage to exist.)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_config, out_dir_for, RESULTS_ROOT

from common.io_utils import write_manifest, write_results
from common.systems import (
    find_limit_cycle_sl,
    find_limit_cycle_vdp,
    reference_trajectory,
    stuart_landau,
    van_der_pol,
)
from floquet.periodic_sanode import PeriodicSANODE
from floquet.train import barron_norm
from floquet.rho import learned_orbit, rho_certificate, rho_on_orbit

from run_F0_autonomous import (
    eps_tube,
    learned_period,
    monodromy_over,
    offset_ic,
)

DEV = torch.device("cpu")


# --------------------------------------------------------------------- #
def warm_start_autonomous(ckpt_path: Path, T_hat: float, hidden_dim: int,
                          n_t: int, init: str = "mean") -> PeriodicSANODE:
    """Build an autonomous model initialized from a periodic checkpoint."""
    src = PeriodicSANODE(device=DEV, data_dim=2, hidden_dim=hidden_dim,
                         T_hat=T_hat, time_steps_per_period=n_t,
                         method="rk4", encoding="periodic")
    src.load_state_dict(torch.load(ckpt_path, map_location=DEV))

    dst = PeriodicSANODE(device=DEV, data_dim=2, hidden_dim=hidden_dim,
                         T_hat=T_hat, time_steps_per_period=n_t,
                         method="rk4", encoding="autonomous")
    with torch.no_grad():
        for name in ("fc1_time_1", "fc1_time_2", "fc3_time_1", "fc3_time_2"):
            getattr(dst, name).weight.copy_(getattr(src, name).weight)
        for name in ("b_time_1", "b_time_2"):
            s, d = getattr(src, name), getattr(dst, name)
            bias = s.bias.clone()
            if init == "phase0":            # phi(0) = (sin 0, cos 0) = (0, 1)
                bias = bias + s.weight[:, 1]
            d.bias.copy_(bias)
            d.weight.zero_()                # multiplies the zero time feature
    return dst


def finetune(model: PeriodicSANODE, train_t: torch.Tensor,
             train_u: torch.Tensor, T_hat: float, rho_star: float,
             mu_stab: float, epochs: int, lr: float = 1e-3,
             orbit_refresh: int = 50, fit_weight: float = 100.0,
             lambda_barron: float = 1e-4, log_every: int = 200) -> dict:
    """Condition-B fine-tuning; mirrors floquet.train.train_floquet."""
    n_t = int(train_t.shape[0])
    anchor = train_u[0, 0]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, 400, 0.7)
    mse = nn.MSELoss()
    orbit_x = train_u[:, 0, :].to(DEV).float()
    orbit_t = train_t.to(DEV).float()
    fallback_epochs = 0
    best_score, best_state = float("inf"), None

    for ep in range(epochs):
        if ep % orbit_refresh == 0 and ep > 0:
            orb = learned_orbit(model, anchor, n_relax_periods=5, n_pts=n_t)
            if orb is not None:
                orbit_x, orbit_t = orb
            else:
                fallback_epochs += orbit_refresh

        traj = model.one_period_trajectory(train_u[0])
        loss = (fit_weight * mse(traj, train_u.to(DEV))
                + lambda_barron * barron_norm(model))
        rho = rho_on_orbit(model, orbit_x, orbit_t)
        loss = loss + mu_stab * torch.relu(rho - rho_star) ** 2

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(loss):
            opt.step()
        sched.step()

        val = float(loss.item())
        if np.isfinite(val) and val < best_score:
            best_score = val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if (ep + 1) % log_every == 0:
            print(f"    ep {ep+1}/{epochs}  loss={val:.4f}  "
                  f"rho={float(rho.item()):.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    true_span = (train_u[:, 0, :].max(dim=0).values
                 - train_u[:, 0, :].min(dim=0).values)
    rho_final = rho_certificate(model, anchor,
                                reference_diameter=float(true_span.norm()))
    with torch.no_grad():
        final_fit = float(mse(model.one_period_trajectory(train_u[0]),
                              train_u.to(DEV)).item())
    return {"rho_final": rho_final, "final_fit_mse": final_fit,
            "fallback_epochs": fallback_epochs}


# --------------------------------------------------------------------- #
def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "F5_warmstart")
    write_manifest(cfg, out)
    (out / "checkpoints").mkdir(exist_ok=True)

    f1_ckpt_dir = (RESULTS_ROOT / cfg.get("f1_stage", cfg.get("stage", "smoke"))
                   / "F1_certification" / "checkpoints")
    if not f1_ckpt_dir.is_dir():
        raise SystemExit(f"F1 checkpoints not found at {f1_ckpt_dir}; "
                         "run F1 first (same stage) or set f1_stage.")

    systems = {
        "stuart_landau": dict(rhs=stuart_landau(), cycle=find_limit_cycle_sl(),
                              rho_star=cfg["rho_star_sl"]),
        "van_der_pol": dict(rhs=van_der_pol(0.5), cycle=find_limit_cycle_vdp(0.5),
                            rho_star=cfg["rho_star_vdp"]),
    }
    K = int(cfg["n_periods"])
    init_mode = cfg.get("init", "mean")
    rows = []
    for sys_name, S in systems.items():
        rhs = S["rhs"]
        T_hat, P0 = S["cycle"]
        t_one = np.linspace(0.0, T_hat, cfg["n_t_period"])
        orbit = reference_trajectory(rhs, P0, t_one, rtol=1e-11, atol=1e-13)
        Gamma = reference_trajectory(rhs, P0, np.linspace(0, T_hat, 801),
                                     rtol=1e-12, atol=1e-14)
        x0 = offset_ic(rhs, np.asarray(P0, float), cfg["ic_offset"])
        for seed in range(cfg["n_seeds"]):
            ckpt = f1_ckpt_dir / f"{sys_name}_periodic_B_s{seed}.pt"
            if not ckpt.is_file():
                print(f"[F5] {sys_name} s{seed}: no F1 checkpoint, skipped")
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = warm_start_autonomous(ckpt, T_hat, cfg["hidden_dim"],
                                          cfg["n_t_period"], init=init_mode)

            # does the transfer alone already carry a closed orbit?
            T_init, xstar_init = learned_period(model, P0, T_hat)
            closed_at_init = int(np.isfinite(T_init))
            lam_init = float("nan")
            if closed_at_init:
                lam_mx, lam_mn, _ = monodromy_over(model, xstar_init, T_init)
                lam_init = (lam_mn if abs(lam_mx - 1.0) < abs(lam_mn - 1.0)
                            else lam_mx)
            print(f"[F5] {sys_name} s{seed}: transfer-only closed orbit: "
                  f"{bool(closed_at_init)}"
                  + (f" (lam_perp={lam_init:.4f})" if closed_at_init else ""))

            res = finetune(
                model,
                train_t=torch.tensor(t_one, dtype=torch.float32),
                train_u=torch.tensor(orbit, dtype=torch.float32).unsqueeze(1),
                T_hat=T_hat, rho_star=S["rho_star"], mu_stab=cfg["mu_stab"],
                epochs=cfg["epochs"], lr=float(cfg.get("lr", 1e-3)),
                log_every=max(1, cfg["epochs"] // 3),
            )
            rho_t = res["rho_final"]
            if rho_t is None:
                rho_t = float("nan")
            torch.save(model.state_dict(),
                       out / "checkpoints" / f"{sys_name}_{init_mode}_s{seed}.pt")

            T_th, xstar = learned_period(model, P0, T_hat)
            if np.isnan(T_th):
                rows.append(dict(system=sys_name, seed=seed, failed=1,
                                 closed_at_init=closed_at_init,
                                 lam_perp_init=lam_init, init=init_mode))
                print(f"[F5] {sys_name} s{seed}: no closed learned orbit "
                      "after fine-tuning")
                continue
            lam_max, lam_min, detM = monodromy_over(model, xstar, T_th)
            lam_perp = (lam_min if abs(lam_max - 1.0) < abs(lam_min - 1.0)
                        else lam_max)
            et = eps_tube(model, rhs, Gamma, T_hat)

            ts = np.linspace(0.0, K * T_hat, K * 200 + 1)
            truth = reference_trajectory(rhs, x0, ts, rtol=1e-11, atol=1e-13)
            with torch.no_grad():
                pred = model.integrate(
                    torch.tensor(x0[None, :], dtype=torch.float32),
                    torch.tensor(ts, dtype=torch.float32))[:, 0, :].numpy()
            err = np.linalg.norm(pred - truth, axis=1)
            marks = err[::200]
            np.save(out / f"strobe_{sys_name}_s{seed}.npy", marks)
            ks = np.arange(len(marks))
            grow = marks < 0.8 * np.max(np.linalg.norm(Gamma, axis=1))
            slope = (float(np.polyfit(ks[grow], marks[grow], 1)[0])
                     if grow.sum() > 2 else float("nan"))
            v = float(np.linalg.norm(rhs(0.0, P0)))
            positive = int(np.isfinite(rho_t) and lam_perp < 1.0)
            rows.append(dict(
                system=sys_name, seed=seed, failed=0, positive=positive,
                closed_at_init=closed_at_init, lam_perp_init=lam_init,
                init=init_mode, fit_mse=res["final_fit_mse"],
                rho_tilde=rho_t, T_theta=T_th, T_hat=T_hat,
                lam_perp=lam_perp, det_M=detM,
                gap=abs(lam_perp - rho_t) if np.isfinite(rho_t) else float("nan"),
                eps_tube=et, sup_err=float(err.max()),
                strobe_final=float(marks[-1]), drift_slope=slope,
                drift_pred=v * abs(T_th - T_hat),
            ))
            print(f"[F5] {sys_name} s{seed}: POSITIVE={bool(positive)} "
                  f"rho~={rho_t:.4f} lam_perp={lam_perp:.4f} "
                  f"eps_tube={et:.4f} T_th-T^={T_th-T_hat:+.2e} "
                  f"slope={slope:.3e}")

    if not rows:
        raise SystemExit("no F5 rows produced; check F1 checkpoints")
    ok = [r for r in rows if not r["failed"]]
    fields = sorted({k for r in rows for k in r}, key=lambda s: s)
    with (out / "per_seed.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def med(sys_name, key):
        v = [r[key] for r in ok
             if r["system"] == sys_name and np.isfinite(r.get(key, np.nan))]
        return float(np.median(v)) if v else float("nan")

    res_out = {"n_models": len(rows), "n_ok": len(ok),
               "n_positive": int(sum(r.get("positive", 0) for r in ok)),
               "init": init_mode}
    for s in systems:
        res_out[s] = {k: med(s, k) for k in
                      ("rho_tilde", "lam_perp", "gap", "eps_tube",
                       "sup_err", "strobe_final", "drift_slope", "drift_pred")}
        res_out[s]["n_positive"] = int(sum(
            r.get("positive", 0) for r in ok if r["system"] == s))
    write_results(res_out, out)
    print(json.dumps(res_out, indent=1))


if __name__ == "__main__":
    main()
