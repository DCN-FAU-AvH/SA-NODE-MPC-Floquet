"""Long-horizon ODE datasets for MPC-SA-NODE experiments.

Extends the reference dataloaders of [LLLZ24] with Van der Pol and with explicit
constructors for the long-horizon benchmarks of the paper:
the pendulum (T = 5, 10, 15, 20), the forced Duffing equation (T = 15),
and the Van der Pol oscillator.

Each constructor returns `(t, u)` tensors of shapes `(N_t,)` and
`(N_t, N_traj, 2)`; reference trajectories are computed via
`scipy.integrate.solve_ivp` with RK45 and tight tolerances so the data can
serve as ground truth for sup-norm error diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
import torch
from scipy.integrate import solve_ivp


@dataclass
class LongHorizonConfig:
    name: str
    T: float
    N_t: int
    grid_max: float
    grid_step: float
    rhs: Callable[[float, np.ndarray], list]
    rtol: float = 1e-8
    atol: float = 1e-10


def _pendulum(t: float, a: np.ndarray) -> list:
    return [a[1], -np.sin(a[0])]


def _forced_duffing(t: float, a: np.ndarray) -> list:
    return [a[1], a[0] - a[0] ** 3 + 0.1 * np.cos(np.pi * t)]


def _van_der_pol(mu: float) -> Callable[[float, np.ndarray], list]:
    def rhs(t: float, a: np.ndarray) -> list:
        return [a[1], mu * (1.0 - a[0] ** 2) * a[1] - a[0]]

    return rhs


PRESETS = {
    "pendulum_T5": LongHorizonConfig(
        name="pendulum_T5", T=5.0, N_t=101, grid_max=2.0, grid_step=0.2, rhs=_pendulum,
    ),
    "pendulum_T10": LongHorizonConfig(
        name="pendulum_T10", T=10.0, N_t=201, grid_max=2.0, grid_step=0.4, rhs=_pendulum,
    ),
    "pendulum_T15": LongHorizonConfig(
        name="pendulum_T15", T=15.0, N_t=301, grid_max=2.0, grid_step=0.4, rhs=_pendulum,
    ),
    "pendulum_T20": LongHorizonConfig(
        name="pendulum_T20", T=20.0, N_t=401, grid_max=2.0, grid_step=0.4, rhs=_pendulum,
    ),
    "duffing_T15": LongHorizonConfig(
        name="duffing_T15",
        T=15.0,
        N_t=301,
        grid_max=1.5,
        grid_step=0.3,
        rhs=_forced_duffing,
    ),
}


def _initial_conditions(grid_max: float, step: float) -> np.ndarray:
    xs = np.arange(-grid_max, grid_max + step / 2, step)
    ys = np.arange(-grid_max, grid_max + step / 2, step)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel()], axis=1)


def simulate(
    config: LongHorizonConfig,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Return `(t, u, ic)` tensors for a long-horizon preset."""
    t = np.linspace(0.0, config.T, config.N_t)
    ics = _initial_conditions(config.grid_max, config.grid_step)
    N_traj = ics.shape[0]
    u = np.zeros((config.N_t, N_traj, 2), dtype=np.float64)
    for j, ic in enumerate(ics):
        sol = solve_ivp(
            config.rhs,
            (0.0, config.T),
            ic,
            t_eval=t,
            method="RK45",
            rtol=config.rtol,
            atol=config.atol,
        )
        if not sol.success:
            raise RuntimeError(
                f"solve_ivp failed for ic={ic} in preset {config.name}: {sol.message}"
            )
        u[:, j, :] = sol.y.T
    return (
        torch.tensor(t, dtype=torch.float32),
        torch.tensor(u, dtype=torch.float32),
        ics,
    )


def load_preset(name: str) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {list(PRESETS)}")
    return simulate(PRESETS[name])
