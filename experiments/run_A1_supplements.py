"""A1: three zero-training supplements on archived checkpoints.

(1) Proposition 3.7 envelope for P5.  The proposition bounds the predicted-IC error
    by eps * sum_k exp(Lbar (T - tau_k)) with Lbar the largest Lipschitz
    constant of the learned window fields, a posteriori computable.  We
    estimate Lbar as the max spectral norm of D_x f_Theta over the data
    region and the window's time span, and evaluate the envelope.

(2) Thm 4.22 transient.  For the two condition-B seed-0 F1 models, the
    per-period contraction factor of dist(Phi(kT);Gamma) - eps_Gamma before
    saturation, against rho(M) and rho_bar = (1+rho_*)/2.

(3) Global contraction factor q for Prop 4.20.  Max operator norm of the
    Jacobian of the stroboscopic map S_Theta over a grid on the 0.2-tube
    around Gamma -- the directly measured version of the hypothesis that
    Section 5.4 previously read off the local rho(M).

Outputs: results/full/A1_supplements/results.json (consumed by make_tables).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.systems import (
    find_limit_cycle_sl,
    find_limit_cycle_vdp,
    stuart_landau,
    van_der_pol,
)
from floquet.periodic_sanode import PeriodicSANODE
from mpc.window_sanode import WindowSANODE

import os
RESULTS = Path("results") / os.environ.get("STAGE", "full")
DEV = torch.device("cpu")


# ------------------------------------------------------------------ #
# (1) Proposition 3.7 envelope on the archived P1 windows
# ------------------------------------------------------------------ #
def window_lipschitz(model):
    """Global Lipschitz bound of x -> f_Theta(x,t), valid for ALL x and t.

    For the ReLU branch f_i(x) = W_i^T ReLU(A_i x + b_i(t)), the Jacobian is
    W_i^T diag(s) A_i with s in {0,1}^P, so ||D_x f_i|| <= ||W_i|| ||A_i||
    everywhere; the field stacks the branch rows, and the sum of the branch
    bounds dominates the spectral norm of the stacked Jacobian.  A sampled
    bound on a box is NOT valid here: the pendulum reaches |x_1| ~ 24 on the
    rotating trajectories, far outside any sampling box.
    """
    total = 0.0
    for fc1, fc3 in [(model.fc1_time_1, model.fc3_time_1),
                     (model.fc1_time_2, model.fc3_time_2)]:
        total += float(torch.linalg.matrix_norm(fc3.weight, ord=2)
                       * torch.linalg.matrix_norm(fc1.weight, ord=2))
    return total


def p5_envelope():
    src = RESULTS / "P1_pendulum"
    z = np.load(src / "trajectories.npz")
    t = z["t"]
    T = float(t[-1])
    ck = sorted((src / "checkpoints").glob("window_*.pt"))
    taus_right, lips = [], []
    for p in ck:
        b = torch.load(p, map_location=DEV, weights_only=True)
        t0, t1 = float(b["t_start"]), float(b["t_end"])
        m = WindowSANODE(device=DEV, data_dim=2, hidden_dim=128,
                         t_start=t0, t_end=t1,
                         time_steps=int(round((t1 - t0) / 0.1)) + 1,
                         non_linearity="relu")
        m.load_state_dict(b["state_dict"])
        m.eval()
        taus_right.append(t1)      # the proposition sums over tau_1..tau_N
        lips.append(window_lipschitz(m))
    Lbar = max(lips)
    # eps in the proposition is the realized per-window tolerance
    import csv as _csv
    with (src / "per_window.csv").open() as fh:
        eps = max(float(r["err_Linfty_in_window"]) for r in _csv.DictReader(fh))
    env = eps * sum(np.exp(Lbar * (T - tk)) for tk in taus_right)
    meas = json.loads((RESULTS / "P5_predicted_ic" / "results.json")
                      .read_text())["pred_ic_sup_err"]
    return {"Lbar": Lbar, "eps_win": float(eps), "envelope": float(env), "measured": float(meas),
            "log10_envelope": float(np.log10(env))}


# ------------------------------------------------------------------ #
# (2) transient decay for Thm 4.22
# ------------------------------------------------------------------ #
def transient(system, ck_name, rhs, T_hat, P0, K=8):
    m = PeriodicSANODE(data_dim=2, hidden_dim=64, T_hat=T_hat, device=DEV,
                       encoding="periodic")
    m.load_state_dict(torch.load(
        RESULTS / "F1_certification" / "checkpoints" / ck_name,
        map_location=DEV, weights_only=True))
    m.eval()
    G = solve_ivp(rhs, (0, T_hat), P0, t_eval=np.linspace(0, T_hat, 801),
                  rtol=1e-12, atol=1e-14).y.T
    dG = lambda x: float(np.linalg.norm(G - x, axis=1).min())
    v = np.asarray(rhs(0.0, P0), float)
    n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    x0 = np.asarray(P0, float) + 0.25 * n
    with torch.no_grad():
        ds = []
        for k in range(K + 1):
            ts = torch.linspace(0.0, max(k, 1e-9) * T_hat, max(200 * k, 2) + 1)
            xk = m.integrate(torch.tensor(x0[None, :], dtype=torch.float32),
                             ts)[-1, 0].numpy()
            ds.append(dG(xk))
    ds = np.array(ds)
    floor = ds[-3:].mean()
    excess = ds - floor
    ratios = [float(excess[k + 1] / excess[k])
              for k in range(len(excess) - 1)
              if excess[k] > 3 * floor and excess[k + 1] > 0]
    return {"dists": ds.tolist(), "floor": float(floor),
            "ratios": ratios,
            "median_ratio": float(np.median(ratios)) if ratios else None}


# ------------------------------------------------------------------ #
# (3) global contraction factor over the tube
# ------------------------------------------------------------------ #
def global_q(system, ck_name, rhs, T_hat, P0, half=0.2, stride=8):
    m = PeriodicSANODE(data_dim=2, hidden_dim=64, T_hat=T_hat, device=DEV,
                       encoding="periodic")
    m.load_state_dict(torch.load(
        RESULTS / "F1_certification" / "checkpoints" / ck_name,
        map_location=DEV, weights_only=True))
    m.eval()
    G = solve_ivp(rhs, (0, T_hat), P0, t_eval=np.linspace(0, T_hat, 401),
                  rtol=1e-12, atol=1e-14).y.T
    tang = np.gradient(G, axis=0)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    X = np.concatenate([G + a * nrm for a in (-half, 0.0, half)])[::stride]
    ts = torch.linspace(0.0, T_hat, 401)
    x = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    S = m.integrate(x, ts)[-1]
    J = torch.stack([
        torch.autograd.grad(S[:, i].sum(), x, retain_graph=True)[0]
        for i in range(2)], dim=1)
    q = torch.linalg.matrix_norm(J, ord=2)
    return {"q_max": float(q.max()), "q_median": float(q.median()),
            "frac_below_1": float((q < 1).float().mean()), "n_pts": len(X)}


def main() -> None:
    out = RESULTS / "A1_supplements"
    out.mkdir(exist_ok=True)
    res = {}
    print("[A1] (1) Proposition 3.7 envelope on P5 ...")
    res["p5_envelope"] = p5_envelope()
    print("   ", res["p5_envelope"])

    sl_T, sl_P0 = find_limit_cycle_sl()
    vdp_T, vdp_P0 = find_limit_cycle_vdp(0.5)
    for name, ck, rhs, T, P0 in [
        ("stuart_landau", "stuart_landau_periodic_B_s0.pt", stuart_landau(), sl_T, sl_P0),
        ("van_der_pol", "van_der_pol_periodic_B_s0.pt", van_der_pol(0.5), vdp_T, vdp_P0),
    ]:
        print(f"[A1] (2) transient decay, {name} ...")
        res[f"transient_{name}"] = transient(name, ck, rhs, T, P0)
        print("   ", {k: v for k, v in res[f"transient_{name}"].items() if k != "dists"})
        print(f"[A1] (3) global q, {name} ...")
        res[f"q_{name}"] = global_q(name, ck, rhs, T, P0)
        print("   ", res[f"q_{name}"])

    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("[A1] written")


if __name__ == "__main__":
    main()
