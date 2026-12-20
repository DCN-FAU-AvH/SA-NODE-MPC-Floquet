"""ODE benchmark systems and high-accuracy scipy reference flows.

Systems
-------
pendulum        x' = y,  y' = -sin x                     (conservative)
forced_duffing  x' = y,  y' = x - x^3 + 0.1 cos(pi t)    (non-autonomous)
van_der_pol(mu) x1' = x2, x2' = mu (1-x1^2) x2 - x1      (limit cycle)
stuart_landau   r' = r (A - r^2), theta' = omega          (limit cycle r*=sqrt(A))

Reference trajectories are always computed with scipy.solve_ivp RK45,
rtol 1e-8 / atol 1e-10 for training data and rtol 1e-12 / atol 1e-14 for
limit-cycle location, matching the protocol stated in the paper.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
#  Right-hand sides
# ---------------------------------------------------------------------------


def van_der_pol(mu: float) -> Callable:
    def rhs(t: float, a) -> List[float]:
        return [a[1], mu * (1.0 - a[0] ** 2) * a[1] - a[0]]

    return rhs


def stuart_landau(A: float = 0.1, omega: float = 1.0) -> Callable:
    """Cartesian Stuart-Landau: limit cycle radius sqrt(A), period 2*pi/omega."""

    def rhs(t: float, a) -> List[float]:
        x, y = a
        r2 = x * x + y * y
        return [(A - r2) * x - omega * y, (A - r2) * y + omega * x]

    return rhs


# ---------------------------------------------------------------------------
#  Reference flows
# ---------------------------------------------------------------------------


def reference_trajectory(
    rhs: Callable,
    x0,
    t_eval: np.ndarray,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> np.ndarray:
    """Integrate rhs from x0, sampled at t_eval. Returns (N_t, d)."""
    sol = solve_ivp(
        rhs,
        [float(t_eval[0]), float(t_eval[-1])],
        list(np.asarray(x0, dtype=float)),
        method="RK45",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    return sol.y.T


def find_limit_cycle_vdp(mu: float = 0.5) -> Tuple[float, np.ndarray]:
    """Locate the Van der Pol limit cycle: returns (period T_LC, base point P0).

    P0 is the upward crossing of the section {x1 = 0, x2 > 0}.
    For mu = 0.5 this gives T_LC = 6.3807 (checked against direct
    integration and against the archived head-to-head run).
    """
    rhs = van_der_pol(mu)
    warm = solve_ivp(
        rhs,
        [0.0, 300.0],
        [2.0, 0.0],
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
        dense_output=True,
    )
    x_on = warm.sol(300.0)
    fine = solve_ivp(
        rhs,
        [0.0, 40.0],
        list(x_on),
        method="RK45",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    td = np.linspace(0.0, 40.0, 400_000)
    yd = fine.sol(td)
    xings = [
        td[i - 1] + (-yd[0, i - 1]) / (yd[0, i] - yd[0, i - 1]) * (td[i] - td[i - 1])
        for i in range(1, len(td))
        if yd[0, i - 1] < 0.0 < yd[0, i] and yd[1, i] > 0.0
    ]
    if len(xings) < 2:
        raise RuntimeError("failed to locate two section crossings")
    T_lc = float(xings[1] - xings[0])
    P0 = fine.sol(xings[0]).astype(np.float64)
    return T_lc, P0


def find_limit_cycle_sl(A: float = 0.1, omega: float = 1.0) -> Tuple[float, np.ndarray]:
    """Stuart-Landau limit cycle: exact period 2*pi/omega, base point (sqrt(A), 0)."""
    return 2.0 * np.pi / omega, np.array([np.sqrt(A), 0.0])


def offset_ic(rhs, P0: np.ndarray, dist: float) -> np.ndarray:
    """Initial condition at distance `dist` from P0, normal to the flow."""
    v = np.asarray(rhs(0.0, P0), dtype=float)
    n = np.array([-v[1], v[0]])
    n /= np.linalg.norm(n)
    return P0 + dist * n
