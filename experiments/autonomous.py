"""Autonomous models from random weights or the mean periodic bias."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from baselines.floquet.train import train_floquet
from baselines.systems import reference_trajectory
from sanode.io import digest

from .encoding import system_parameters


def cases(c):
    for name in ("stuart_landau", "van_der_pol"):
        for seed in range(1 if c["smoke"] else c["n_seeds"]):
            for init in ("random", "transfer"):
                yield dict(system=name, seed=seed, init=init)


def transfer(directory, case):
    """The oscillating part has zero mean. Copy the constant term."""
    manifest = json.loads((directory / "manifest.json").read_text())
    status = json.loads((directory / "completion.json").read_text())
    target = dict(
        system=case["system"],
        seed=case["seed"],
        encoding="periodic",
        condition="B",
        source="nominal",
    )
    key = f"{manifest['cases'].index(target):03d}/model.pt"
    if status["failed"] or digest(directory / key) != status["files"][key]:
        raise ValueError(f"Invalid source field {key}")
    state = torch.load(directory / key, map_location="cpu", weights_only=True)
    for i in [1, 2]:
        key = f"b_time_{i}.weight"
        state[key] = torch.zeros_like(state[key][:, :1])
    return state


def terminal(model, base, period, smoke):
    """Relax the learned field and measure its speed and local Jacobian."""
    duration = (1 if smoke else 30) * period
    t = torch.linspace(0, duration, max(2, int(100 * duration)))
    with torch.no_grad():
        x = model.integrate(torch.tensor(base[None, :], dtype=torch.float32), t)[-1]
    if not torch.isfinite(x).all() or x.norm() > 50:
        return dict(escaped=True)
    x.requires_grad_()
    f = model.dynamics(torch.zeros(1), x)
    J = torch.stack(
        [torch.autograd.grad(f[0, i], x, retain_graph=True)[0][0] for i in range(2)]
    )
    eigenvalues = np.linalg.eigvals(J.detach().numpy())
    return dict(
        escaped=False,
        terminal_speed=float(f.detach().norm()),
        max_real_part=float(eigenvalues.real.max()),
    )


def load_weights(ckpt: Path) -> dict:
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)

    def g(k):
        return sd[k].detach().numpy().astype(float)

    return dict(
        A1=g("fc1_time_1.weight"),
        A2=g("fc1_time_2.weight"),
        c1=g("b_time_1.bias"),
        c2=g("b_time_2.bias"),
        W1=g("fc3_time_1.weight").ravel(),
        W2=g("fc3_time_2.weight").ravel(),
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

    def rhs(t, x):
        return f(x)

    # relax onto the attractor for 20 nominal periods
    sol = solve_ivp(
        rhs,
        (0.0, 20.0 * T_hat),
        np.asarray(P0, float),
        rtol=1e-10,
        atol=1e-12,
        dense_output=False,
    )
    if not sol.success:
        raise ArithmeticError("Relaxation failed")
    xstar = sol.y[:, -1]
    fx = f(xstar)
    speed = float(np.linalg.norm(fx))
    if speed < 1e-6:
        return dict(status="EQUILIBRIUM", speed=speed)
    nvec = fx / speed

    # first return to the section through xstar, after half a period
    sol2 = solve_ivp(
        rhs, (0.0, 1.6 * T_hat), xstar, rtol=1e-10, atol=1e-12, dense_output=True
    )
    if not sol2.success:
        raise ArithmeticError("Section integration failed")

    def s_of(t):
        return float((sol2.sol(t) - xstar) @ nvec)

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
    if not sol3.success:
        raise ArithmeticError("Variational integration failed")
    V = sol3.y[2:, -1].reshape(2, 2)
    lam = np.abs(np.linalg.eigvals(V))
    lam_max, lam_min = float(lam.max()), float(lam.min())
    lam_perp = lam_min if abs(lam_max - 1.0) < abs(lam_min - 1.0) else lam_max
    return dict(
        status="OK",
        speed=speed,
        T_ver=float(T_ver),
        closure=closure,
        lam_perp=lam_perp,
        lam_tangent=lam_max if lam_perp == lam_min else lam_min,
        det_M=float(abs(np.linalg.det(V))),
    )


def run(out, case, c):
    rhs, period, base, rho_star = system_parameters(case["system"], c)
    times = np.linspace(0.0, period, c["n_t_period"])
    orbit = reference_trajectory(rhs, base, times, rtol=1e-11, atol=1e-13)
    warm = case["init"] == "transfer"
    state = transfer(out.parent.parent / "encoding", case) if warm else None
    epochs = 2 if c["smoke"] else c["transfer_epochs" if warm else "epochs"]
    fit = train_floquet(
        device=torch.device("cpu"),
        train_t=torch.tensor(times, dtype=torch.float32),
        train_u=torch.tensor(orbit, dtype=torch.float32).unsqueeze(1),
        T_hat=period,
        condition="B",
        rho_star=rho_star,
        mu_stab=c["mu_stab"],
        hidden_dim=c["hidden_dim"],
        epochs=epochs,
        seed=case["seed"],
        log_every=max(1, epochs // 3),
        encoding="autonomous",
        lr=c["transfer_lr"] if warm else 0.003,
        initial_state=state,
    )
    model = fit["model"]
    torch.save(model.state_dict(), out / "model.pt")
    result = terminal(model, base, period, c["smoke"])
    if not c["smoke"] and not result["escaped"]:
        result.update(verify_one(out / "model.pt", period, base))
    result["relaxed_proxy"] = fit["rho_final"]
    return result
