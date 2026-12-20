"""Unseen initial states and independent numerical references."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ellipj, ellipkinc

from sanode.fit_tools import fingerprint
from sanode.galerkin import distance, initial, solve
from sanode.io import ROOT, require
from sanode.odes import reference


def cases(c):
    for d in [c["high_d"], *c["dimensions"]]:
        yield dict(task="burgers", d=d)
    for name in c["osc_steps"]:
        yield dict(task="oscillator", name=name)


def burgers(out, case, c):
    d = case["d"]
    x = initial(c["burgers_n"], d, c["burgers_seed"])
    new = json.loads((ROOT / "configs/burgers_fit.json").read_text())
    samples = [x] + [
        initial(n, d, s)
        for n, s in [
            (new["n_train"], new["train_seed"]),
            (new["n_valid"], new["valid_seed"]),
        ]
    ]
    all_ic = np.concatenate(samples)
    if len(np.unique(all_ic[:, :8], axis=0)) != len(all_ic):
        raise ArithmeticError("Overlapping initial data")

    def integrate(data, ratio):
        return solve(data, c["burgers_steps"], c["dt"], c["h"] / ratio, c["nu"])

    t = perf_counter()
    coarse = integrate(x, 1)
    elapsed = perf_counter() - t
    fine = integrate(x, 2)
    error = distance(coarse, fine)
    check = dict(
        n=len(x),
        ic_sha=fingerprint(x),
        coarse_seconds=elapsed,
        time_max=error.max(),
        time_rms=np.mean(error**2) ** 0.5,
    )
    y = fine if d == c["high_d"] else coarse
    if d == c["high_d"]:
        low = integrate(x[:, : c["mesh_check_d"]], 2)
        diff = distance(low, fine)
        check.update(space_max=diff.max(), space_rms=np.mean(diff**2) ** 0.5)
        if diff.max() > c["space_tol"]:
            other = integrate(x[:, :192], 2)
            e = distance(other, fine)
            check.update(space192_max=e.max(), space192_rms=np.mean(e**2) ** 0.5)
            if e.max() > c["space_tol"]:
                raise ArithmeticError("Unresolved finer spatial mesh")
    if error.max() > (c["time_tol"] if d == c["high_d"] else 1.0e-5):
        raise ArithmeticError("Unresolved timestep")
    np.save(out / "truth.npy", y)
    return check


def elliptic_solution(initial, t):
    """Undamped pendulum in unwrapped coordinates, including the grid separatrices."""
    out = np.empty((len(t), len(initial), 2))
    for j, (q, v) in enumerate(initial):
        m = np.sin(q / 2) ** 2 + (v / 2) ** 2
        k = np.sqrt(m)
        if m == 0:
            out[:, j] = 0
        elif m == 1:
            require(q == 0 and abs(v) == 2, "Unexpected separatrix")
            # arcsin(tanh(t)) becomes inaccurate as tanh tends to one.
            out[:, j, 0] = np.sign(v) * 2 * np.arctan(np.sinh(t))
            out[:, j, 1] = v / np.cosh(t)
        elif m < 1:
            start = ellipkinc(np.arctan2(np.sin(q / 2), v / 2), m)
            s, c, _, _ = ellipj(start + t, m)
            out[:, j, 0] = 2 * np.arcsin(np.clip(k * s, -1, 1))
            out[:, j, 1] = 2 * k * c
        else:
            start = ellipkinc(q / 2, 1 / m)
            _, _, d, am = ellipj(start + np.sign(v) * k * t, 1 / m)
            out[:, j, 0] = 2 * am
            out[:, j, 1] = 2 * np.sign(v) * k * d
    return out


def independent_reference(name, x, t):
    if name == "pendulum":
        return elliptic_solution(x, t)
    require(name == "duffing", "Unsupported oscillator")

    def rhs(s, y):
        f = np.empty_like(y)
        f[0::2] = y[1::2]
        q = y[0::2]
        f[1::2] = q * (1 - q * q) + np.cos(np.pi * s) / 10
        return f

    sol = solve_ivp(
        rhs, [0, t[-1]], x.ravel(), method="RK45", t_eval=t, rtol=3e-12, atol=2e-14
    )
    require(sol.success, "Duffing reference check failed")
    return sol.y.T.reshape(len(t), len(x), 2)


def oscillator(out, case, c):
    name = case["name"]
    settings = json.loads((ROOT / "configs/oscillators.json").read_text())
    from .oscillator_fit import sampling

    train, valid = sampling(dict(settings, smoke=False), name)
    r = settings["systems"][name]["radius"]

    def draw(n, seed):
        return np.random.default_rng(seed).uniform(-r, r, (n, 2))

    x = draw(c["osc_n"], c["osc_seed"] + int(name == "duffing"))
    all_ic = np.concatenate([train, valid, x])
    if len(np.unique(all_ic, axis=0)) != len(all_ic):
        raise ArithmeticError("Overlapping samples")
    steps = c["osc_steps"][name]
    t = np.arange(steps + 1) * c["dt"]
    y = reference(name, x, steps, c["dt"])
    check = independent_reference(name, x, t)
    diff = np.linalg.norm(y - check, axis=-1)
    if diff.max() > 1.0e-5:
        raise ArithmeticError(f"Unresolved reference {diff.max()}")
    np.save(out / "truth.npy", y)
    return dict(
        n=len(x),
        ic_sha=fingerprint(x),
        independent_max=diff.max(),
        independent_rms=np.mean(diff**2) ** 0.5,
    )


def run(out, case, c):
    return {"oscillator": oscillator, "burgers": burgers}[case["task"]](out, case, c)
