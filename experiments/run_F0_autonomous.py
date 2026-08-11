"""F0: the autonomous arm -- Theorem 4.13 and Corollary 4.18 in their own regime.

Every other Floquet run uses the periodic or the linear time encoding, so the
central autonomous theorem and the exact planar certification chain are never
exercised by an experiment.  This run closes that gap.  The time features are
identically zero, so the trained field is autonomous by construction and
eta = 0: Theorem 4.13 and Corollary 4.18 apply as stated, with no reduction.

Per trained model the run reports the full chain:
  rho_tilde     the divergence surrogate the loss trains (over T_hat);
  T_Theta       the learned period, from the first return to the section;
  lam_perp      the transverse multiplier rho(DP_Theta(x*)), from the
                monodromy over the learned period (tangent multiplier ~ 1);
  gap           |lam_perp - rho_tilde|, the O(eps) error of Cor 4.18(ii);
  eps_tube      the constant of Assumption 4.4 measured on the 0.2-tube;
  drift_slope   linear fit of the stroboscopic error over K periods,
                against the phase-drift prediction v*|T_Theta - T_hat|.

Outputs: results/<stage>/F0_autonomous/{results.json, per_seed.csv,
strobe_*.npy, checkpoints/}.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_config, out_dir_for

from common.io_utils import write_manifest, write_results
from common.systems import (
    find_limit_cycle_sl,
    find_limit_cycle_vdp,
    reference_trajectory,
    stuart_landau,
    van_der_pol,
)
from floquet.monodromy import jacobian
from floquet.train import train_floquet

DEV = torch.device("cpu")


def offset_ic(rhs, P0, dist):
    v = np.asarray(rhs(0.0, P0), dtype=float)
    n = np.array([-v[1], v[0]])
    return P0 + dist * n / np.linalg.norm(n)


def learned_period(model, P0, T_hat, n=4001):
    """First return of the learned flow to the section through P0 near T_hat.

    The section is the hyperplane through the relaxed anchor x* orthogonal to
    the learned field there; the crossing time is located on a fine grid and
    refined by linear interpolation of the signed section coordinate.
    """
    x = torch.tensor(np.asarray(P0, float)[None, :], dtype=torch.float32)
    with torch.no_grad():
        # relax for 20 nominal periods onto the learned cycle
        ts = torch.linspace(0.0, 20.0 * T_hat, 20 * 200 + 1)
        xstar = model.integrate(x, ts)[-1]
        f0 = model.dynamics(torch.zeros(1), xstar)[0].numpy()
        nvec = f0 / np.linalg.norm(f0)
        ts2 = torch.linspace(0.0, 1.5 * T_hat, n)
        traj = model.integrate(xstar, ts2)[:, 0, :].numpy()
    s = (traj - xstar[0].numpy()) @ nvec
    t2 = ts2.numpy()
    # first upward zero crossing of s after half a period
    lo = np.searchsorted(t2, 0.5 * T_hat)
    for i in range(lo, n - 1):
        if s[i] < 0.0 <= s[i + 1]:
            w = -s[i] / (s[i + 1] - s[i])
            return float(t2[i] + w * (t2[i + 1] - t2[i])), xstar[0].numpy()
    return float("nan"), xstar[0].numpy()


def monodromy_over(model, xstar, T, n=4001):
    """Fundamental matrix of the variational equation over [0, T] by RK4."""
    x = torch.tensor(xstar[None, :], dtype=torch.float32)
    ts = torch.linspace(0.0, T, n)
    with torch.no_grad():
        orb = model.integrate(x, ts)[:, 0, :]
    V = np.eye(2)
    h = float(ts[1] - ts[0])
    with torch.no_grad():
        J = jacobian(model, orb, ts).numpy()
    for k in range(n - 1):
        Jm = 0.5 * (J[k] + J[k + 1])
        k1 = J[k] @ V
        k2 = Jm @ (V + 0.5 * h * k1)
        k3 = Jm @ (V + 0.5 * h * k2)
        k4 = J[k + 1] @ (V + h * k3)
        V = V + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    lam = np.abs(np.linalg.eigvals(V))
    return float(lam.max()), float(lam.min()), float(abs(np.linalg.det(V)))


def eps_tube(model, rhs, Gamma, T_hat, half=0.2, n_t=41, stride=16):
    tang = np.gradient(Gamma, axis=0)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    X = np.concatenate([Gamma + a * nrm for a in (-half, 0.0, half)])[::stride]
    ts = np.linspace(0.0, T_hat, n_t)
    with torch.no_grad():
        pred = model.integrate(torch.tensor(X, dtype=torch.float32),
                               torch.tensor(ts, dtype=torch.float32)).numpy()
    worst = 0.0
    for k, x0 in enumerate(X):
        tr = solve_ivp(rhs, (0.0, T_hat), x0, t_eval=ts,
                       rtol=1e-11, atol=1e-13).y.T
        worst = max(worst, float(np.linalg.norm(pred[:, k, :] - tr, axis=1).max()))
    return worst


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "F0_autonomous")
    write_manifest(cfg, out)
    (out / "checkpoints").mkdir(exist_ok=True)

    systems = {
        "stuart_landau": dict(rhs=stuart_landau(), cycle=find_limit_cycle_sl(),
                              rho_star=cfg["rho_star_sl"]),
        "van_der_pol": dict(rhs=van_der_pol(0.5), cycle=find_limit_cycle_vdp(0.5),
                            rho_star=cfg["rho_star_vdp"]),
    }
    K = int(cfg["n_periods"])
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
            res = train_floquet(
                device=DEV,
                train_t=torch.tensor(t_one, dtype=torch.float32),
                train_u=torch.tensor(orbit, dtype=torch.float32).unsqueeze(1),
                T_hat=T_hat, condition="B", rho_star=S["rho_star"],
                mu_stab=cfg["mu_stab"], hidden_dim=cfg["hidden_dim"],
                epochs=cfg["epochs"], seed=seed,
                log_every=max(1, cfg["epochs"] // 3),
                encoding="autonomous",
            )
            model = res["model"]
            rho_t = res["rho_final"]
            if rho_t is None:          # relaxation closure test failed
                rho_t = float("nan")
            torch.save(model.state_dict(),
                       out / "checkpoints" / f"{sys_name}_B_s{seed}.pt")

            T_th, xstar = learned_period(model, P0, T_hat)
            if np.isnan(T_th):
                rows.append(dict(system=sys_name, seed=seed, failed=1))
                continue
            lam_max, lam_min, detM = monodromy_over(model, xstar, T_th)
            # for an autonomous planar field the tangent multiplier is 1 and
            # the transverse multiplier is the other eigenvalue = det M / 1
            lam_perp = lam_min if abs(lam_max - 1.0) < abs(lam_min - 1.0) else lam_max
            et = eps_tube(model, rhs, Gamma, T_hat)

            # deployment: stroboscopic error at the nominal period marks
            ts = np.linspace(0.0, K * T_hat, K * 200 + 1)
            truth = reference_trajectory(rhs, x0, ts, rtol=1e-11, atol=1e-13)
            with torch.no_grad():
                pred = model.integrate(
                    torch.tensor(x0[None, :], dtype=torch.float32),
                    torch.tensor(ts, dtype=torch.float32))[:, 0, :].numpy()
            err = np.linalg.norm(pred - truth, axis=1)
            marks = err[::200]                        # k = 0..K
            np.save(out / f"strobe_{sys_name}_s{seed}.npy", marks)
            ks = np.arange(len(marks))
            grow = marks < 0.8 * np.max(np.linalg.norm(Gamma, axis=1))
            slope = float(np.polyfit(ks[grow], marks[grow], 1)[0]) if grow.sum() > 2 else float("nan")
            v = float(np.linalg.norm(rhs(0.0, P0)))
            rows.append(dict(
                system=sys_name, seed=seed, failed=0,
                rho_tilde=rho_t, T_theta=T_th, T_hat=T_hat,
                lam_perp=lam_perp, lam_tangent=lam_max if lam_perp == lam_min else lam_min,
                det_M=detM, gap=abs(lam_perp - rho_t),
                eps_tube=et, sup_err=float(err.max()),
                strobe_final=float(marks[-1]), drift_slope=slope,
                drift_pred=v * abs(T_th - T_hat),
            ))
            print(f"[F0] {sys_name} s{seed}: rho~={rho_t:.4f} "
                  f"lam_perp={lam_perp:.4f} gap={abs(lam_perp-rho_t):.4f} "
                  f"eps_tube={et:.4f} T_th-T^={T_th-T_hat:+.2e} slope={slope:.3e}")

    ok = [r for r in rows if not r["failed"]]
    with (out / "per_seed.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def med(sys_name, key):
        v = [r[key] for r in ok if r["system"] == sys_name]
        return float(np.median(v)) if v else float("nan")

    res_out = {"n_models": len(rows), "n_ok": len(ok)}
    for s in systems:
        res_out[s] = {k: med(s, k) for k in
                      ("rho_tilde", "lam_perp", "gap", "eps_tube",
                       "sup_err", "strobe_final", "drift_slope", "drift_pred")}
        res_out[s]["max_period_gap"] = max(
            (abs(r["T_theta"] - r["T_hat"]) for r in ok if r["system"] == s),
            default=float("nan"))
    write_results(res_out, out)
    print(json.dumps(res_out, indent=1))


if __name__ == "__main__":
    main()
