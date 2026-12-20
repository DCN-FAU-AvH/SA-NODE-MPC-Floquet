"""Reference grids for the original pendulum and forced Duffing fits."""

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


PRESETS = {
    "pendulum_T10": LongHorizonConfig(
        name="pendulum_T10",
        T=10.0,
        N_t=201,
        grid_max=2.0,
        grid_step=0.4,
        rhs=_pendulum,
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
