"""F3: measured time-oscillation of trained periodic-encoding models.

The near-autonomy assumption of the paper bounds the C^1 oscillation

    eta := sup_{x in tube, t} ( |f_Theta(x,t) - fbar_Theta(x)|
                                + |D_x f_Theta(x,t) - D_x fbar_Theta(x)| ),

where fbar_Theta is the time average of the learned field over one
period.  This experiment retrains the two flagship certified models
deterministically (same seeds and configs as C1 and F1) and measures
eta on the tube of radius 0.2 around the limit cycle, together with the
scale references sup|f_Theta| and the one-period flow error.
"""

from __future__ import annotations

import numpy as np
import torch

from _common import load_config, out_dir_for

from common.io_utils import write_manifest, write_results
from common.systems import (
    find_limit_cycle_sl,
    find_limit_cycle_vdp,
    reference_trajectory,
    stuart_landau,
    van_der_pol,
)
from floquet.monodromy import jacobian, monodromy
from floquet.train import train_floquet




def tube_points(rhs, P0, T_hat, radius: float, n_s: int, n_r: int):
    """Points gamma(s) + r n(s) on the tube of the limit cycle."""
    s_grid = np.linspace(0.0, T_hat, n_s, endpoint=False)
    orbit = reference_trajectory(rhs, P0, np.concatenate([[0.0], s_grid[1:]]),
                                 rtol=1e-10, atol=1e-13)
    pts = []
    for k, s in enumerate(s_grid):
        g = orbit[k]
        v = np.asarray(rhs(s, g), dtype=float)
        n = np.array([-v[1], v[0]])
        n /= max(np.linalg.norm(n), 1e-12)
        for r in np.linspace(-radius, radius, n_r):
            pts.append(g + r * n)
    return np.asarray(pts)


@torch.no_grad()
def oscillation(model, X: np.ndarray, T_hat: float, n_t: int = 64):
    """C^0 and Jacobian oscillation of f_Theta on the point set X."""
    x = torch.tensor(X, dtype=torch.float32, device=model.device)
    t_grid = np.linspace(0.0, T_hat, n_t, endpoint=False)
    vals, jacs = [], []
    for tv in t_grid:
        t = torch.full((x.shape[0],), float(tv))
        phi = model.time_features(t)
        pre1 = x @ model.fc1_time_1.weight.t() + model.b_time_1(phi)
        pre2 = x @ model.fc1_time_2.weight.t() + model.b_time_2(phi)
        f1 = torch.tanh(pre1) @ model.fc3_time_1.weight.t()
        f2 = torch.tanh(pre2) @ model.fc3_time_2.weight.t()
        vals.append(torch.cat([f1, f2], dim=1))
        jacs.append(jacobian(model, x, t))
    F = torch.stack(vals)            # (n_t, N, 2)
    J = torch.stack(jacs)            # (n_t, N, 2, 2)
    Fbar = F.mean(dim=0)
    Jbar = J.mean(dim=0)
    eta_c0 = float((F - Fbar).norm(dim=2).max())
    eta_jac = float(
        torch.linalg.matrix_norm(J - Jbar, ord=2).max()
    )
    sup_f = float(F.norm(dim=2).max())
    return eta_c0, eta_jac, sup_f




def one_period_flow_error(model, rhs, P0, T_hat, n_t: int = 101) -> float:
    """max_t |Phi_Theta(t;p) - Phi_f(t;p)| over one period, phase 0."""
    t_arr = np.linspace(0.0, T_hat, n_t)
    truth = reference_trajectory(rhs, P0, t_arr, rtol=1e-11, atol=1e-13)
    with torch.no_grad():
        sol = model.integrate(
            torch.tensor(P0[None, :], dtype=torch.float32),
            torch.tensor(t_arr, dtype=torch.float32),
        )
    pred = sol[:, 0, :].cpu().numpy()
    return float(np.linalg.norm(pred - truth, axis=1).max())


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "F3_oscillation")
    write_manifest(cfg, out)
    dev = torch.device("cpu")

    cases = {
        "van_der_pol": dict(rhs=van_der_pol(0.5), cycle=find_limit_cycle_vdp(0.5),
                            rho_star=cfg["rho_star_vdp"], seed=cfg["seed_vdp"],
                            epochs=cfg["epochs_vdp"]),
        "stuart_landau": dict(rhs=stuart_landau(), cycle=find_limit_cycle_sl(),
                              rho_star=cfg["rho_star_sl"], seed=cfg["seed_sl"],
                              epochs=cfg["epochs_sl"]),
    }

    results = {}
    for name, S in cases.items():
        T_hat, P0 = S["cycle"]
        rhs = S["rhs"]
        t_arr = np.linspace(0.0, T_hat, cfg["n_t_period"])
        u = reference_trajectory(rhs, P0, t_arr, rtol=1e-10, atol=1e-13)
        X = tube_points(rhs, P0, T_hat, cfg["tube_radius"],
                        cfg["n_s_tube"], cfg["n_r_tube"])
        X_t = torch.tensor(X, dtype=torch.float32)
        results[name] = {}
        for variant, lam in [("plain", 0.0),
                             ("penalized", cfg["lambda_osc"])]:
            print(f"[F3] training {name} / {variant} "
                  f"(seed {S['seed']}, lambda_osc={lam})", flush=True)
            res = train_floquet(
                device=dev,
                train_t=torch.tensor(t_arr, dtype=torch.float32),
                train_u=torch.tensor(u, dtype=torch.float32).unsqueeze(1),
                T_hat=T_hat, condition="B", rho_star=S["rho_star"],
                mu_stab=cfg["mu_stab"], hidden_dim=cfg["hidden_dim"],
                epochs=S["epochs"], seed=S["seed"],
                osc_points=(X_t if lam > 0 else None), lambda_osc=lam,
                log_every=max(1, S["epochs"] // 3),
            )
            ckpt = out / "checkpoints"
            ckpt.mkdir(exist_ok=True)
            torch.save(res["model"].state_dict(),
                       ckpt / f"{name}_{variant}.pt")
            eta_c0, eta_jac, sup_f = oscillation(res["model"], X, T_hat)
            eps_hat = one_period_flow_error(res["model"], rhs, P0, T_hat)
            mono = monodromy(res["model"], P0, n_pts=8001)
            mono_lo = monodromy(res["model"], P0, n_pts=2001)
            if mono is not None and mono_lo is not None:
                print(f"[F3] mono convergence {name}/{variant}: "
                      f"lam_max {mono_lo['lam_max']:.5f}(2001) "
                      f"{mono['lam_max']:.5f}(8001)", flush=True)
            results[name][variant] = {
                "eta_c0": eta_c0,
                "eta_jac": eta_jac,
                "eta_c1": eta_c0 + eta_jac,
                "sup_f": sup_f,
                "one_period_flow_err": eps_hat,
                "eta_over_supf": eta_c0 / sup_f,
                "rho_final": res["rho_final"],
                "final_fit_mse": res["final_fit_mse"],
                "monodromy": mono,
            }
            print(f"[F3] {name}/{variant}: eta_c0={eta_c0:.4f} "
                  f"eta_jac={eta_jac:.4f} sup|f|={sup_f:.3f} "
                  f"eps_hat={eps_hat:.4f} rho={res['rho_final']} "
                  f"mono={mono}", flush=True)

    write_results(results, out)


if __name__ == "__main__":
    main()
