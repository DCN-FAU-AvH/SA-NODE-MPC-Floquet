"""F1: Floquet certification study, a 2x2 ablation.

Two systems (Stuart-Landau, Van der Pol mu=0.5) x two architectures
(periodic sin/cos time encoding vs the raw linear time bias of the
original SA-NODE) x two losses (A: trajectory loss only; B: + Floquet
loss), many seeds.  Each trained model is deployed autonomously for K
periods from an initial condition at distance 0.2 from the orbit (the
linear-encoding arm resets its clock each period, matching the protocol
of the original architecture).  The post-hoc certificate rho_T(Theta) is
evaluated on the learned orbit for every run.

Outcome classes per seed:
  certified   rho_final is finite and <= rho_star
  stable      rho_final finite, rho_star < rho_final < 1
  unstable    learned flow diverged/degenerate, or rho_final >= 1
"""

from __future__ import annotations

import numpy as np
import torch

from _common import load_config, out_dir_for

from common.io_utils import write_csv, write_manifest, write_results
from common.systems import (
    find_limit_cycle_sl,
    find_limit_cycle_vdp,
    reference_trajectory,
    stuart_landau,
    van_der_pol,
)
from floquet.deploy import deploy_errors
from floquet.monodromy import monodromy
from floquet.train import train_floquet


def offset_ic(rhs, P0: np.ndarray, dist: float) -> np.ndarray:
    """Initial condition at distance `dist` from P0, normal to the flow."""
    v = np.asarray(rhs(0.0, P0), dtype=float)
    n = np.array([-v[1], v[0]])
    n /= np.linalg.norm(n)
    return P0 + dist * n


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "F1_certification")
    write_manifest(cfg, out)
    dev = torch.device("cpu")

    systems = {
        "stuart_landau": dict(
            rhs=stuart_landau(), cycle=find_limit_cycle_sl(),
            rho_star=cfg["rho_star_sl"],
        ),
        "van_der_pol": dict(
            rhs=van_der_pol(0.5), cycle=find_limit_cycle_vdp(0.5),
            rho_star=cfg["rho_star_vdp"],
        ),
    }

    n_t = cfg["n_t_period"]
    all_rows = []
    summary = {}
    for sys_name, S in systems.items():
        T_hat, P0 = S["cycle"]
        rhs = S["rhs"]
        rho_star = float(S["rho_star"])
        t_arr = np.linspace(0.0, T_hat, n_t)
        u = reference_trajectory(rhs, P0, t_arr, rtol=1e-10, atol=1e-13)
        train_t = torch.tensor(t_arr, dtype=torch.float32)
        train_u = torch.tensor(u, dtype=torch.float32).unsqueeze(1)
        x0 = offset_ic(rhs, P0, cfg["ic_offset"])

        for encoding in ("periodic", "linear"):
            for cond in ("A", "B"):
                cls = {"certified": 0, "stable": 0, "unstable": 0}
                rhos, final_errs, strobe_stack = [], [], []
                lams, n_det_pass = [], 0
                for seed in range(cfg["n_seeds"]):
                    print(f"[F1] {sys_name} {encoding} cond {cond} seed {seed}",
                          flush=True)
                    res = train_floquet(
                        device=dev, train_t=train_t, train_u=train_u,
                        T_hat=T_hat, condition=cond, rho_star=rho_star,
                        mu_stab=cfg["mu_stab"], hidden_dim=cfg["hidden_dim"],
                        epochs=cfg["epochs"], seed=seed, encoding=encoding,
                        log_every=max(1, cfg["epochs"] // 2),
                    )
                    ckpt = out / "checkpoints"
                    ckpt.mkdir(exist_ok=True)
                    torch.save(
                        res["model"].state_dict(),
                        ckpt / f"{sys_name}_{encoding}_{cond}_s{seed}.pt",
                    )
                    dep = deploy_errors(
                        res["model"], rhs, x0, cfg["n_periods"],
                        n_pts_per_period=n_t,
                    )
                    rho = res["rho_final"]
                    mono = monodromy(res["model"], P0)
                    lam_max = mono["lam_max"] if mono else None
                    # Classification is by the transverse spectral radius
                    # rho(M) = max_i |lambda_i|, the quantity that governs
                    # stability of the deployed time-periodic model.  The
                    # determinant surrogate rho_final is recorded separately:
                    # it is what the Floquet loss controls, and it equals the
                    # transverse multiplier only in the autonomous limit.
                    if (lam_max is None or not np.isfinite(lam_max)
                            or lam_max >= 1.0 or dep["exploded"]):
                        klass = "unstable"
                    elif lam_max <= rho_star:
                        klass = "certified"
                    else:
                        klass = "stable"
                    det_pass = (rho is not None and np.isfinite(rho)
                                and rho <= rho_star)
                    cls[klass] += 1
                    rhos.append(rho if rho is not None else np.inf)
                    lams.append(lam_max if lam_max is not None else np.inf)
                    n_det_pass += int(det_pass)
                    final_errs.append(dep["final_err"])
                    strobe_stack.append(dep["strobe_err"])
                    all_rows.append(
                        {
                            "system": sys_name, "encoding": encoding,
                            "condition": cond, "seed": seed,
                            "rho_final": rho,
                            "rho_on_true_orbit": res["rho_on_true_orbit"],
                            "lam_max": lam_max,
                            "lam_min": mono["lam_min"] if mono else None,
                            "det_M": mono["det_M"] if mono else None,
                            "det_pass": bool(det_pass),
                            "class": klass, "final_err": dep["final_err"],
                            "sup_err": dep["sup_err"],
                            "exploded": dep["exploded"],
                            "fit_mse": res["final_fit_mse"],
                            "wall_time_sec": res["wall_time_sec"],
                        }
                    )
                finite_rhos = [r for r in rhos if np.isfinite(r)]
                finite_lams = [l for l in lams if np.isfinite(l)]
                key = f"{sys_name}_{encoding}_{cond}"
                summary[key] = {
                    "classes": cls,
                    "rho_min": float(np.min(finite_rhos)) if finite_rhos else None,
                    "rho_median": float(np.median(finite_rhos)) if finite_rhos else None,
                    "rho_max": float(np.max(finite_rhos)) if finite_rhos else None,
                    "lam_max_min": float(np.min(finite_lams)) if finite_lams else None,
                    "lam_max_median": float(np.median(finite_lams)) if finite_lams else None,
                    "lam_max_max": float(np.max(finite_lams)) if finite_lams else None,
                    "n_det_pass": int(n_det_pass),
                    "final_err_median": float(np.median(final_errs)),
                    "final_err_max": float(np.max(final_errs)),
                }
                np.save(out / f"strobe_{key}.npy", np.array(strobe_stack))
                print(f"[F1] {key}: {cls}")

    write_csv(all_rows, out / "per_seed.csv")
    write_results(
        {
            "summary": summary,
            "rho_star_sl": cfg["rho_star_sl"],
            "rho_star_vdp": cfg["rho_star_vdp"],
            "n_seeds": cfg["n_seeds"],
            "n_periods": cfg["n_periods"],
        },
        out,
    )


if __name__ == "__main__":
    main()
