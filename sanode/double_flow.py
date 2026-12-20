"""Independent NumPy evaluator of the exported ReLU fields in physical time."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


class Exported:
    def __init__(self, state, scale=1.0):
        w = {
            k.removeprefix("core."): np.asarray(v, dtype=np.float64)
            for k, v in state.items()
        }
        self.scale = float(scale)
        self.sa = "space" in w
        if self.sa:
            self.out = w["output"]
            self.d, p = self.out.shape
            self.matrix = w["space"].reshape(self.d * p, self.d).T
            self.clock = w["time"].reshape(-1)
            self.bias = w["bias"].reshape(-1)
        else:
            self.out = w["readout.weight"].T
            self.d = self.out.shape[1]
            self.offset = w["readout.bias"]
            self.matrix = w["hidden.weight"][:, : self.d].T
            self.clock = (
                w["hidden.weight"][:, -1]
                if w["hidden.weight"].shape[1] > self.d
                else 0.0
            )
            self.bias = w["hidden.bias"]

    def __call__(self, t, x):
        h = x @ self.matrix + (self.bias + (t / self.scale) * self.clock)
        np.maximum(h, 0, out=h)
        if self.sa:
            return (h.reshape(*x.shape[:-1], *self.out.shape) * self.out).sum(-1)
        return h @ self.out + self.offset


def advance(f, x, begin, dt, steps, substeps=1, method="rk4"):
    """Double-precision post-step samples, independent of the training PyTorch loop."""
    out = []
    h = dt / substeps
    for j in range(steps):
        for k in range(substeps):
            t = begin + (j * substeps + k) * h
            a = f(t, x)
            if method == "rk4":
                b = f(t + h / 2, x + h / 2 * a)
                c = f(t + h / 2, x + h / 2 * b)
                d = f(t + h, x + h * c)
                a = (a + 2 * (b + c) + d) / 6
            elif method != "euler":
                raise ValueError(method)
            x = x + h * a
        out.append(x)
    return np.stack(out)


def adaptive_path(f, x, begin, dt, steps, rtol=1.0e-8):
    """High-accuracy cross-check for one IC with the model's clock, split at switches."""
    grid = begin + np.arange(steps + 1) * dt
    sol = solve_ivp(
        f,
        (begin, grid[-1]),
        x,
        t_eval=grid,
        method="DOP853",
        rtol=rtol,
        atol=rtol * 0.01,
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.y.T[1:], sol.nfev


def predict(
    fields, cuts, x0, observations, dt, substeps=1, method="rk4", absolute=False
):
    """No reference curve is available. Internal nodes record the left state."""
    if not set(observations).issubset(cuts[1:-1]):
        raise ValueError("Invalid observation")
    if len(fields) != (1 if absolute else len(cuts) - 1):
        raise ValueError("Missing field")
    result = [x0[None]]
    for j, (left, right) in enumerate(zip(cuts[:-1], cuts[1:])):
        x = observations.get(left, result[-1][-1])
        result.append(
            advance(
                fields[0 if absolute else j],
                x,
                left * dt if absolute else 0.0,
                dt,
                right - left,
                substeps,
                method,
            )
        )
    return np.concatenate(result)
