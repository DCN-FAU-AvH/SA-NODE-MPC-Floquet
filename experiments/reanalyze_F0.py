"""Re-analysis of the F0 checkpoints with a genuine return-map fixed point.

The first analysis took one section crossing of a relaxed trajectory and
called the variational matrix over that segment a monodromy.  When the orbit
does not close, that object has no unit tangent multiplier and its spectrum
certifies nothing.  Here the fixed point of the first-return map is solved
for properly.

The field is autonomous and planar.  The section through the relaxed anchor
x0, orthogonal to the field there, is one-dimensional; parametrize it by the
signed offset a along the unit vector w with w ~ f(x0)^perp.  The scalar
equation g(a) = <w, P_Theta(x0 + a w) - (x0 + a w)> = 0 is solved by the
secant method.  Reported per model:

  fp_residual     |P_Theta(x*) - x*|, the fixed-point (closure) residual;
  T_theta         the return time at x*;
  multipliers     |eigenvalues| of the monodromy over [0, T_theta] at x*,
                  which for a genuine closed orbit are {1, lam_perp};
  tangent_dev     |lam_tangent - 1|, the internal consistency check;
  lam_perp        the transverse multiplier, only meaningful if both
                  residual and tangent_dev are small.

Writes results/full/F0_autonomous/reanalysis.json and per_seed_fp.csv.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.systems import find_limit_cycle_sl, find_limit_cycle_vdp
from experiments.run_F0_autonomous import monodromy_over


def monodromy_eigs(model, xstar, T, n=4001):
    """Complex eigenvalues of the fundamental matrix over [0, T]."""
    import experiments.run_F0_autonomous as F
    import numpy as _np
    x = torch.tensor(xstar[None, :], dtype=torch.float32)
    ts = torch.linspace(0.0, T, n)
    with torch.no_grad():
        orb = model.integrate(x, ts)[:, 0, :]
    V = _np.eye(2)
    h = float(ts[1] - ts[0])
    from floquet.monodromy import jacobian
    with torch.no_grad():
        J = jacobian(model, orb, ts).numpy()
    for k in range(n - 1):
        Jm = 0.5 * (J[k] + J[k + 1])
        k1 = J[k] @ V
        k2 = Jm @ (V + 0.5 * h * k1)
        k3 = Jm @ (V + 0.5 * h * k2)
        k4 = J[k + 1] @ (V + h * k3)
        V = V + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return _np.linalg.eigvals(V)
from floquet.periodic_sanode import PeriodicSANODE

import os
RESULTS = Path("results") / os.environ.get("STAGE", "full") / "F0_autonomous"
DEV = torch.device("cpu")


def flow(model, x, T, n_per_unit=400):
    n = max(int(T * n_per_unit), 2)
    ts = torch.linspace(0.0, float(T), n)
    with torch.no_grad():
        return model.integrate(
            torch.tensor(np.asarray(x, float)[None, :], dtype=torch.float32),
            ts)[-1, 0].numpy()


def return_map(model, x, T_hat, nvec, x0):
    """P_Theta(x) and its return time: first crossing of the section after
    half a nominal period, located on a fine grid and refined linearly.

    The section through x0 orthogonal to the field is {x: (x-x0).n = 0} with
    n = f(x0)/|f(x0)|; crossings are sign changes of (x-x0).n.  (An earlier
    version detected sign changes of the offset along the IN-section
    direction w = f^perp, i.e. crossings of the wrong hyperplane.)"""
    n = 6001
    ts = torch.linspace(0.0, 1.6 * T_hat, n)
    with torch.no_grad():
        traj = model.integrate(
            torch.tensor(np.asarray(x, float)[None, :], dtype=torch.float32),
            ts)[:, 0, :].numpy()
    s = (traj - x0) @ nvec
    t = ts.numpy()
    lo = np.searchsorted(t, 0.4 * T_hat)
    for i in range(lo, n - 1):
        if s[i] < 0.0 <= s[i + 1]:
            lam = -s[i] / (s[i + 1] - s[i])
            tc = t[i] + lam * (t[i + 1] - t[i])
            xc = traj[i] + lam * (traj[i + 1] - traj[i])
            return xc, float(tc)
    return None, float("nan")


def solve_fixed_point(model, x0, T_hat, w, nvec, n_iter=30, tol=1e-6):
    """Secant on a -> <w, P(x0+aw) - (x0+aw)>, offsets along w = f^perp."""
    def g(a):
        x = x0 + a * w
        Px, _ = return_map(model, x, T_hat, nvec, x0)
        if Px is None:
            return None
        return float((Px - x) @ w)
    a0, a1 = 0.0, 0.05
    g0, g1 = g(a0), g(a1)
    if g0 is None or g1 is None:
        return None
    for _ in range(n_iter):
        if abs(g1 - g0) < 1e-14:
            break
        a2 = a1 - g1 * (a1 - a0) / (g1 - g0)
        a0, g0, a1 = a1, g1, a2
        g1 = g(a1)
        if g1 is None:
            return None
        if abs(g1) < tol:
            break
    return x0 + a1 * w


def main() -> None:
    systems = {
        "stuart_landau": find_limit_cycle_sl(),
        "van_der_pol": find_limit_cycle_vdp(0.5),
    }
    rows = []
    for ck in sorted((RESULTS / "checkpoints").glob("*.pt")):
        sys_name = ck.stem.rsplit("_B_s", 1)[0]
        seed = int(ck.stem.rsplit("_B_s", 1)[1])
        T_hat, P0 = systems[sys_name]
        m = PeriodicSANODE(data_dim=2, hidden_dim=64, T_hat=T_hat, device=DEV,
                           encoding="autonomous")
        m.load_state_dict(torch.load(ck, map_location=DEV, weights_only=True))
        m.eval()

        # relax onto the attractor, then set up the section there
        x0 = flow(m, np.asarray(P0, float), 30.0 * T_hat, n_per_unit=100)
        with torch.no_grad():
            f0 = m.dynamics(torch.zeros(1), torch.tensor(
                x0[None, :], dtype=torch.float32))[0].numpy()
        speed = float(np.linalg.norm(f0))
        x_t = torch.tensor(x0[None, :], dtype=torch.float32,
                           requires_grad=True)
        f_t = m.dynamics(torch.zeros(1), x_t)
        J = torch.stack([torch.autograd.grad(f_t[0, i], x_t,
                                             retain_graph=True)[0][0]
                         for i in range(2)]).detach().numpy()
        eigJ = np.linalg.eigvals(J)
        if (not np.isfinite(f0).all()) or np.linalg.norm(x0) > 50.0:
            rows.append(dict(system=sys_name, seed=seed, status="diverged"))
            print(f"[F0-fp] {sys_name} s{seed}: diverged")
            continue
        if speed < 1e-5 and eigJ.real.max() < 0:
            rows.append(dict(system=sys_name, seed=seed,
                             status="stable_equilibrium", final_speed=speed,
                             re_eig_max=float(eigJ.real.max())))
            print(f"[F0-fp] {sys_name} s{seed}: stable equilibrium, "
                  f"|f|={speed:.1e}, max Re(eig)={eigJ.real.max():.3f}")
            continue
        w = np.array([-f0[1], f0[0]]) / np.linalg.norm(f0)
        nvec = f0 / np.linalg.norm(f0)

        xstar = solve_fixed_point(m, x0, T_hat, w, nvec)
        if xstar is None:
            rows.append(dict(system=sys_name, seed=seed, status="no_return"))
            print(f"[F0-fp] {sys_name} s{seed}: no return to section")
            continue
        Px, T_th = return_map(m, xstar, T_hat, nvec, x0)
        res = float(np.linalg.norm(Px - xstar))
        # complex eigenvalues of the monodromy; the tangent check is
        # min_i |lambda_i - 1| over COMPLEX eigenvalues, not over moduli
        lam_c = monodromy_eigs(m, xstar, T_th)
        tangent_dev = float(min(abs(l - 1.0) for l in lam_c))
        lam_perp = float(min(abs(l) for l in lam_c))
        lam_max, lam_min = float(max(abs(l) for l in lam_c)), lam_perp
        detM = float(abs(np.prod(lam_c)))
        rows.append(dict(system=sys_name, seed=seed, status="ok",
                         fp_residual=res, T_theta=T_th, T_hat=T_hat,
                         lam_max=lam_max, lam_min=lam_min,
                         tangent_dev=tangent_dev, lam_perp=lam_perp,
                         det_M=detM))
        print(f"[F0-fp] {sys_name} s{seed}: |P(x*)-x*|={res:.2e}  "
              f"T_th-T^={T_th-T_hat:+.3f}  |lams|=({lam_max:.4f},{lam_min:.4f})"
              f"  tangent_dev={tangent_dev:.3f}")

    with (RESULTS / "per_seed_fp.csv").open("w", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        wtr = csv.DictWriter(fh, fieldnames=keys)
        wtr.writeheader()
        wtr.writerows(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    out = {
        "n": len(rows), "n_ok": len(ok),
        "median_fp_residual": float(np.median([r["fp_residual"] for r in ok])) if ok else None,
        "median_tangent_dev": float(np.median([r["tangent_dev"] for r in ok])) if ok else None,
        "median_lam_perp": float(np.median([r["lam_perp"] for r in ok])) if ok else None,
        "median_T_gap": float(np.median([abs(r["T_theta"] - r["T_hat"]) for r in ok])) if ok else None,
    }
    (RESULTS / "reanalysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
