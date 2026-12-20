"""Reference trajectories in the unwrapped physical coordinates of the paper."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def initial_grid(radius):
    a = np.linspace(-radius, radius, 5)
    return np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2)


def reference(name, initial, steps, dt):
    t = np.arange(steps + 1, dtype=float) * dt

    def rhs(s, y):
        x, v = y.reshape(-1, 2).T
        a = -np.sin(x) if name == "pendulum" else x - x**3 + 0.1 * np.cos(np.pi * s)
        return np.stack((v, a), axis=1).ravel()

    if name not in ("pendulum", "duffing"):
        raise ValueError(name)
    sol = solve_ivp(
        rhs,
        (0, t[-1]),
        initial.ravel(),
        method="DOP853",
        t_eval=t,
        rtol=2e-12,
        atol=2e-14,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    u = sol.y.T.reshape(len(t), -1, 2).copy()
    if name == "pendulum":
        # The grid contains both separatrices. Near the saddle roundoff in
        # an IVP solve eventually changes the orbit, even with tight tolerances.
        for j, (x, v) in enumerate(initial):
            if x == 0 and abs(v) == 2:
                u[:, j, 0] = np.sign(v) * (np.pi - 4 * np.arctan(np.exp(-t)))
                u[:, j, 1] = v / np.cosh(t)
    return u


def energy(x):
    return x[..., 1] ** 2 / 2 + 1 - np.cos(x[..., 0])
