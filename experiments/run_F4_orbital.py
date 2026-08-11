"""F4: the orbital guarantee for the deployed periodic architecture.

Zero-training.  Re-reads the archived F1 checkpoints and measures the three
quantities that the orbital theorem of Section 4.4 actually uses, none of
which the earlier experiments recorded:

  eps_Gamma  = dist_H(gamma_Theta, Gamma), the hypothesis (B2);
  rho(M)     = spectral radius of the stroboscopic monodromy, hypothesis (B1);
  eps_tube   = the constant of Assumption 4.4, i.e. the supremum of the
               one-period flow error over the tube -- NOT the base-point
               quantity that run_F3_oscillation.py reports.

It also sweeps the launch phase.  The deployment protocol of F1 launches only
at phase 0, the training phase; the sweep separates orbital convergence from
trajectory (phase) fidelity, which is the distinction the orbital theorem is
posed around.

The obstruction of Proposition 4.20 predicts eps_tube >= (1-q) diam(Gamma)/2:
for an exactly T_hat-periodic field the target's stroboscopic map is the
identity on Gamma, so a strongly contracting learned stroboscopic map cannot
be uniformly one-period close to it.  The table below reports both sides.

Inputs (all reused, nothing is trained):
  results/<stage>/F1_certification/checkpoints/*_periodic_*.pt

Outputs:
  results/<stage>/F4_orbital/{results.json, per_seed.csv, phase_sweep.csv}
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

from _common import load_config, out_dir_for

from common.io_utils import write_manifest, write_results
from common.systems import (
    find_limit_cycle_sl,
    find_limit_cycle_vdp,
    stuart_landau,
    van_der_pol,
)
from floquet.monodromy import monodromy
from floquet.periodic_sanode import PeriodicSANODE

DEV = torch.device("cpu")
N_ORBIT = 801          # samples of Gamma and of gamma_Theta
N_BAND = 5             # transverse offsets in the tube
BAND = 0.2             # tube half-width, matching the deployment offset


def true_cycle(rhs, T_hat, P0, n=N_ORBIT):
    """Gamma, sampled over one period at high accuracy."""
    s = solve_ivp(rhs, (0.0, T_hat), P0, t_eval=np.linspace(0.0, T_hat, n),
                  rtol=1e-12, atol=1e-14)
    return s.y.T


def hausdorff(A, B):
    """Symmetric Hausdorff distance between two sampled closed curves."""
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


def diameter(A):
    d = np.linalg.norm(A[:, None, :] - A[None, :, :], axis=2)
    return float(d.max())


def strobo_fixed_point(model, anchor, T_hat, n_iter=40):
    """Relax to the fixed point of S_Theta = Phi_Theta(T_hat; .) at phase 0.

    f_Theta is exactly T_hat-periodic, so iterating the phase-0 map is the
    same as integrating forward over whole periods.
    """
    x = torch.tensor(np.asarray(anchor, float)[None, :], dtype=torch.float32)
    ts = torch.linspace(0.0, T_hat, 401)
    with torch.no_grad():
        for _ in range(n_iter):
            x = model.integrate(x, ts)[-1]
            if not torch.isfinite(x).all() or x.norm() > 50.0:
                return None
    return x[0].numpy()


def learned_cycle(model, xstar, T_hat, n=N_ORBIT):
    """gamma_Theta: the orbit of the fixed point over one period, phase 0."""
    ts = torch.linspace(0.0, T_hat, n)
    with torch.no_grad():
        sol = model.integrate(torch.tensor(xstar[None, :], dtype=torch.float32), ts)
    return sol[:, 0, :].numpy()


def tube_points(Gamma, half=BAND, n=N_BAND):
    """A transverse band of half-width `half` around Gamma."""
    tang = np.gradient(Gamma, axis=0)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    offs = np.linspace(-half, half, n)
    return np.concatenate([Gamma + a * nrm for a in offs])


def eps_tube(model, rhs, Gamma, T_hat, n_t=41, stride=16):
    """Assumption 4.4's constant: sup over the tube and one period of the
    flow error.  `stride` subsamples the band; the supremum is stable in it."""
    X = tube_points(Gamma)[::stride]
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


def phase_sweep(model, rhs, Gamma, T_hat, x0, n_periods, fracs=(0.0, 0.25, 0.5, 0.75)):
    """Deploy from the same state at several launch phases.

    Returns, per phase, the sup trajectory error and the final distance to
    Gamma: the first is what Theorem 4.13(iii) bounds, the second what the
    orbital theorem bounds.
    """
    ts = np.linspace(0.0, n_periods * T_hat, n_periods * 200 + 1)
    truth = solve_ivp(rhs, (0.0, n_periods * T_hat), x0, t_eval=ts,
                      rtol=1e-11, atol=1e-13).y.T
    out = []
    for fr in fracs:
        with torch.no_grad():
            sol = model.integrate(
                torch.tensor(x0[None, :], dtype=torch.float32),
                torch.tensor(fr * T_hat + ts, dtype=torch.float32),
            )[:, 0, :].numpy()
        err = np.linalg.norm(sol - truth, axis=1)
        dG = np.linalg.norm(Gamma[None, :, :] - sol[:, None, :], axis=2).min(axis=1)
        out.append(dict(phase_frac=fr, sup_err=float(err.max()),
                        final_err=float(err[-1]),
                        final_dist_gamma=float(dG[-1]),
                        sup_dist_gamma_last_period=float(dG[-200:].max())))
    return out


def offset_ic(rhs, P0, dist):
    v = np.asarray(rhs(0.0, P0), dtype=float)
    n = np.array([-v[1], v[0]])
    return P0 + dist * n / np.linalg.norm(n)


def main() -> None:
    cfg = load_config()
    out = out_dir_for(cfg, "F4_orbital")
    write_manifest(cfg, out)

    src = Path("results") / cfg["source_stage"] / "F1_certification" / "checkpoints"
    systems = {
        "stuart_landau": dict(rhs=stuart_landau(), cycle=find_limit_cycle_sl()),
        "van_der_pol": dict(rhs=van_der_pol(0.5), cycle=find_limit_cycle_vdp(0.5)),
    }

    rows, sweeps = [], []
    for sys_name, S in systems.items():
        rhs = S["rhs"]
        T_hat, P0 = S["cycle"]
        Gamma = true_cycle(rhs, T_hat, P0)
        diam = diameter(Gamma)
        x0 = offset_ic(rhs, P0, cfg["ic_offset"])

        for ck in sorted(src.glob(f"{sys_name}_periodic_*.pt")):
            cond, seed = ck.stem.split("_")[-2:]
            model = PeriodicSANODE(data_dim=2, hidden_dim=cfg["hidden_dim"],
                                   T_hat=T_hat, device=DEV, encoding="periodic")
            model.load_state_dict(torch.load(ck, map_location=DEV, weights_only=True))
            model.eval()

            xstar = strobo_fixed_point(model, P0, T_hat)
            if xstar is None:
                continue
            gam = learned_cycle(model, xstar, T_hat)
            mono = monodromy(model, torch.tensor(P0, dtype=torch.float32))
            if mono is None:
                continue
            eG = hausdorff(gam, Gamma)
            et = eps_tube(model, rhs, Gamma, T_hat)
            rows.append(dict(
                system=sys_name, condition=cond, seed=int(seed[1:]),
                rho_M=mono["lam_max"], eps_gamma=eG, eps_tube=et,
                diam_gamma=diam,
                closure=float(np.linalg.norm(gam[-1] - gam[0])),
                obstruction_rhs=0.5 * (1.0 - mono["lam_max"]) * diam,
            ))
            if cond == "B" and int(seed[1:]) == 0:
                for r in phase_sweep(model, rhs, Gamma, T_hat, x0,
                                     cfg["n_periods_sweep"]):
                    r.update(system=sys_name, condition=cond, seed=int(seed[1:]))
                    sweeps.append(r)

    with (out / "per_seed.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (out / "phase_sweep.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sweeps[0].keys()))
        w.writeheader()
        w.writerows(sweeps)

    def med(sys_name, key):
        v = [r[key] for r in rows if r["system"] == sys_name]
        return float(np.median(v)) if v else float("nan")

    res = {"n_models": len(rows)}
    for s in systems:
        res[s] = {
            "median_rho_M": med(s, "rho_M"),
            "median_eps_gamma": med(s, "eps_gamma"),
            "median_eps_tube": med(s, "eps_tube"),
            "diam_gamma": next(r["diam_gamma"] for r in rows if r["system"] == s),
            "median_eps_tube_over_diam": med(s, "eps_tube") / next(
                r["diam_gamma"] for r in rows if r["system"] == s),
            "median_obstruction_rhs": med(s, "obstruction_rhs"),
        }
    res["phase_sweep"] = sweeps
    write_results(res, out)
    print(json.dumps(res, indent=1)[:1200])


if __name__ == "__main__":
    main()
