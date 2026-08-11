"""WindowSANODE: a SA-NODE block that lives on a single time window [t_start, t_end].

The block is a thin subclass of the original SANODE defined in
the reference SA-NODE implementation of [LLLZ24]. Internally it operates on local time
`s = t - t_start in [0, t_end - t_start]`, which means:

(i)  warm-starting from a previous window via `load_state_dict` is
     identity-preserving, because both windows use the same local time
     domain shape;
(ii) the linear-in-time bias `A^2 * s + B` has magnitude bounded by the
     window length `tau_max`, not by the global horizon `T`, which keeps the
     Barron-norm regulariser well-scaled as `T` grows.

The global-time interpretation of the block k is:
    x_dot(t) = f_{Theta_k}(x, t - t_start_k),    t in [t_start_k, t_end_k].
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch

from .models.sa_nodes import SANODE


class WindowSANODE(SANODE):
    """A per-window SA-NODE operating on local time s = t - t_start.

    Parameters mirror `SANODE.__init__` with one change: instead of passing
    the global horizon `T`, the caller passes the absolute window endpoints
    `(t_start, t_end)`. The parent class is then initialised with
    `T = t_end - t_start`.
    """

    def __init__(
        self,
        device: torch.device,
        data_dim: int,
        hidden_dim: int,
        t_start: float,
        t_end: float,
        time_steps: int,
        output_dim: int = 2,
        non_linearity: str = "relu",
        adjoint: bool = False,
    ) -> None:
        if t_end <= t_start:
            raise ValueError(
                f"window requires t_end > t_start (got {t_start=}, {t_end=})"
            )
        window_length = float(t_end) - float(t_start)
        super().__init__(
            device=device,
            data_dim=data_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            non_linearity=non_linearity,
            adjoint=adjoint,
            T=window_length,
            time_steps=time_steps,
        )
        self.t_start = float(t_start)
        self.t_end = float(t_end)
        self.window_length = window_length

    # ------------------------------------------------------------------ #
    #  Integration on arbitrary global-time grids
    # ------------------------------------------------------------------ #

    def integrate_global(
        self,
        u0: torch.Tensor,
        eval_times_global: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate from x(t_start) = u0 on a global-time grid.

        `eval_times_global[0]` must equal `t_start`. Returns the trajectory
        at `eval_times_global[1:]` with shape `(len(eval_times_global)-1,
        *u0.shape)`.
        """
        if eval_times_global.ndim != 1:
            raise ValueError("eval_times_global must be a 1D tensor")
        first = float(eval_times_global[0].item())
        if abs(first - self.t_start) > 1e-6:
            raise ValueError(
                f"eval_times_global[0]={first} must equal t_start={self.t_start}"
            )
        local = eval_times_global - self.t_start
        return self.integrate(u0, eval_times=local)

    def trajectory_global(
        self,
        u0: torch.Tensor,
        eval_times_global: torch.Tensor,
        include_initial: bool = True,
    ) -> torch.Tensor:
        """Full trajectory on a global-time grid.

        If `include_initial=True` the returned tensor has shape
        `(len(eval_times_global), *u0.shape)` with `out[0] = u0`. Otherwise it
        has shape `(len(eval_times_global)-1, *u0.shape)`.
        """
        traj_body = self.integrate_global(u0, eval_times_global)
        if include_initial:
            return torch.cat([u0.unsqueeze(0), traj_body], dim=0)
        return traj_body

    def copy_parameters_from(self, other: Optional["WindowSANODE"]) -> None:
        """Warm-start from another WindowSANODE via state_dict copy.

        Parameter shapes must match exactly, which is automatic when
        `hidden_dim`, `data_dim`, `output_dim`, `non_linearity` are shared and
        the local-time formulation is used.
        """
        if other is None:
            return
        missing, unexpected = self.load_state_dict(other.state_dict(), strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"state_dict mismatch: missing={missing}, unexpected={unexpected}"
            )

    # ------------------------------------------------------------------ #
    #  Dunder niceties
    # ------------------------------------------------------------------ #

    def extra_repr(self) -> str:
        return (
            f"t_start={self.t_start:.4f}, t_end={self.t_end:.4f}, "
            f"hidden_dim={self.hidden_dim}, "
            f"time_steps={self.time_steps}"
        )
