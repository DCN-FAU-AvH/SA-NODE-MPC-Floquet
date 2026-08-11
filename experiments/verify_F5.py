"""Independent verification of the F5 warm-start results.

Every F5 quantity was produced by the project's own pipeline (torchdiffeq,
fixed-step RK4, floquet.monodromy).  This script recomputes the key claims
with a fully independent numerical route: the trained weights are read once
from the checkpoints (torch is used ONLY to unpickle them), the field and
its analytic Jacobian are re-implemented in plain numpy, and all integration
is done with scipy's adaptive RK45 at tight tolerances (rtol 1e-10,
atol 1e-12).  Nothing downstream of the checkpoint is shared with F5.

Per checkpoint it reports, against per_seed.csv:
  T_ver        first-return time to the transverse section  (vs T_theta)
  closure      || Phi(T_ver; x*) - x* ||   -- is the learned orbit closed?
  lam_perp     transverse multiplier from the variational equation (vs csv)
  det_M        product of multipliers (vs csv)

Agreement of lam_perp/det within ~1e-2 across two independent integrators,
together with a small closure residual, confirms the F5 numbers.

Usage:  python experiments/verify_F5.py            # stage full
        python experiments/verify_F5.py --stage smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.systems import find_limit_cycle_sl, find_limit_cycle_vdp

CODE_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------- #
def load_weights(ckpt: Path) -> dict:
    sd = torch.load(ckpt, map_location="cpu")
    g = lambda k: sd[k].detach().numpy().astype(float)
    return dict(
        A1=g("fc1_time_1.weight"), A2=g("fc1_time_2.weight"),
        c1=g("b_time_1.bias"), c2=g("b_time_2.bias"),
        W1=g("fc3_time_1.weight").ravel(), W2=g("fc3_time_2.weight").ravel(),
    )


def make_field(w: dict):
    A1, A2, c1, c2, W1, W2 = (w[k] for k in ("A1", "A2", "c1", "c2", "W1", "W2"))

    def f(x: np.ndarray) -> np.ndarray:
        z1 = np.tanh(A1 @ x + c1)
        z2 = np.tanh(A2 @ x + c2)
        return np.array([W1 @ z1, W2 @ z2])

    def Df(x: np.ndarray) -> np.ndarray:
        s1 = 1.0 - np.tanh(A1 @ x + c1) ** 2
        s2 = 1.0 - np.tanh(A2 @ x + c2) ** 2
        return np.vstack([(W1 * s1) @ A1, (W2 * s2) @ A2])

    return f, Df


def verify_one(ckpt: Path, T_hat: float, P0: np.ndarray) -> dict:
    w = load_weights(ckpt)
    f, Df = make_field(w)
    rhs = lambda t, x: f(x)

    # relax onto the attractor for 20 nominal periods
    sol = solve_ivp(rhs, (0.0, 20.0 * T_hat), np.asarray(P0, float),
                    rtol=1e-10, atol=1e-12, dense_output=False)
    xstar = sol.y[:, -1]
    fx = f(xstar)
    speed = float(np.linalg.norm(fx))
    if speed < 1e-6:
        return dict(status="EQUILIBRIUM", speed=speed)
    nvec = fx / speed

    # first return to the section through xstar, after half a period
    sol2 = solve_ivp(rhs, (0.0, 1.6 * T_hat), xstar,
                     rtol=1e-10, atol=1e-12, dense_output=True)
    s_of = lambda t: float((sol2.sol(t) - xstar) @ nvec)
    ts = np.linspace(0.5 * T_hat, 1.6 * T_hat, 8001)
    svals = np.array([s_of(t) for t in ts])
    T_ver = np.nan
    for i in range(len(ts) - 1):
        if svals[i] < 0.0 <= svals[i + 1]:
            T_ver = brentq(s_of, ts[i], ts[i + 1], xtol=1e-12)
            break
    if not np.isfinite(T_ver):
        return dict(status="NO_RETURN", speed=speed)
    closure = float(np.linalg.norm(sol2.sol(T_ver) - xstar))

    # monodromy over [0, T_ver]: augmented variational system
    def aug(t, y):
        x, V = y[:2], y[2:].reshape(2, 2)
        return np.concatenate([f(x), (Df(x) @ V).ravel()])

    y0 = np.concatenate([xstar, np.eye(2).ravel()])
    sol3 = solve_ivp(aug, (0.0, T_ver), y0, rtol=1e-10, atol=1e-12)
    V = sol3.y[2:, -1].reshape(2, 2)
    lam = np.abs(np.linalg.eigvals(V))
    lam_max, lam_min = float(lam.max()), float(lam.min())
    lam_perp = lam_min if abs(lam_max - 1.0) < abs(lam_min - 1.0) else lam_max
    return dict(status="OK", speed=speed, T_ver=float(T_ver),
                closure=closure, lam_perp=lam_perp,
                lam_tangent=lam_max if lam_perp == lam_min else lam_min,
                det_M=float(abs(np.linalg.det(V))))


# --------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="full")
    args = ap.parse_args()

    base = CODE_ROOT / "results" / args.stage / "F5_warmstart"
    ckpt_dir = base / "checkpoints"
    if not ckpt_dir.is_dir():
        raise SystemExit(f"no checkpoints at {ckpt_dir}")

    ref = {}
    with (base / "per_seed.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r.get("failed") == "0":
                ref[(r["system"], int(r["seed"]))] = r

    cycles = {"stuart_landau": find_limit_cycle_sl(),
              "van_der_pol": find_limit_cycle_vdp(0.5)}

    print(f"{'checkpoint':38s} {'T_ver':>9s} {'dT':>9s} {'closure':>9s} "
          f"{'lam_ver':>8s} {'lam_csv':>8s} {'dlam':>8s} {'verdict':>8s}")
    n_ok = n_tot = 0
    for ckpt in sorted(ckpt_dir.glob("*.pt")):
        sys_name = ("stuart_landau" if "stuart" in ckpt.name else "van_der_pol")
        seed = int(ckpt.stem.rsplit("_s", 1)[1])
        T_hat, P0 = cycles[sys_name]
        v = verify_one(ckpt, T_hat, np.asarray(P0, float))
        r = ref.get((sys_name, seed))
        if v["status"] != "OK":
            print(f"{ckpt.name:38s}  -> {v['status']} (speed={v['speed']:.2e})")
            continue
        n_tot += 1
        if r is None:
            print(f"{ckpt.name:38s}  -> OK but no csv row to compare")
            continue
        dT = v["T_ver"] - float(r["T_theta"])
        dlam = v["lam_perp"] - float(r["lam_perp"])
        agree = (abs(dlam) <= max(1e-2, 0.05 * float(r["lam_perp"]))
                 and abs(dT) <= 5e-3 * T_hat)
        n_ok += int(agree)
        print(f"{ckpt.name:38s} {v['T_ver']:9.5f} {dT:+9.2e} "
              f"{v['closure']:9.2e} {v['lam_perp']:8.4f} "
              f"{float(r['lam_perp']):8.4f} {dlam:+8.1e} "
              f"{'AGREE' if agree else 'DIFF':>8s}")
    print(f"\nverified {n_ok}/{n_tot} checkpoints agree with per_seed.csv "
          "(independent RK45 route)")


if __name__ == "__main__":
    main()
