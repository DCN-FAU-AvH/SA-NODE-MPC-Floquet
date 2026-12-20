"""Independent difference quotients of return maps and deployment mesh checks."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .io import require
from .periodic import cycle


def truth(name, periods, resolution):
    """Tighten the physical reference and sample twice as often."""
    f, t, p = cycle(name)
    tangent = np.asarray(f(0, p))
    x0 = p + 0.2 * np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    times = np.linspace(0, periods * t, periods * resolution + 1)
    result = solve_ivp(
        f, [0, times[-1]], x0, method="DOP853", t_eval=times, rtol=3e-13, atol=3e-15
    )
    require(result.success, "Refining the truth trajectory failed")
    return result.y.T.copy()


def finite_return(state, r):
    """Integrate the centre and four nearby points in one independent IVP."""
    if not r["closed"]:
        return {}
    period = r["model_period"]
    anchor = np.array([r["root_x"], r["root_y"]])
    h = 1e-5
    initial = np.stack([anchor, *(anchor + h * np.eye(2)), *(anchor - h * np.eye(2))])
    branches = []
    for i in [1, 2]:
        A = np.array(state[f"fc1_time_{i}.weight"], dtype=float)
        C = np.array(state[f"b_time_{i}.weight"], dtype=float)
        b = np.array(state[f"b_time_{i}.bias"], dtype=float)
        w = np.array(state[f"fc3_time_{i}.weight"], dtype=float)[0]
        branches.append((A, C, b, w))

    def rhs(s, z):
        if r["encoding"] == "periodic":
            phase = 2 * np.pi * s / period
            time = np.array([np.sin(phase), np.cos(phase)])
        else:
            time = np.array([s])
        x = z.reshape(5, 2)
        return np.stack(
            [np.tanh(x @ A.T + C @ time + b) @ w for A, C, b, w in branches], 1
        ).ravel()

    sol = solve_ivp(
        rhs, [0, period], initial.ravel(), method="DOP853", rtol=4e-13, atol=4e-15
    )
    require(sol.success, "Difference quotient IVP failed")
    final = sol.y[:, -1].reshape(5, 2)
    M = ((final[1:3] - final[3:]) / (2 * h)).T
    rho = float(np.max(np.abs(np.linalg.eigvals(M))))
    require((rho < 1) == r["stable"], "Contradictory numerical classifications")
    return dict(
        independent_closure=np.linalg.norm(final[0] - anchor),
        fd_rho=rho,
        fd_rho_delta=abs(rho - r["rho"]),
        fd_det_delta=abs(np.linalg.det(M) - r["det"]),
    )
