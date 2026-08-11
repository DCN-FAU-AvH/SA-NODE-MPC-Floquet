"""Error monitoring: compute per-(time, trajectory) errors and detect
the first global time at which the error crosses the threshold epsilon.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch


@dataclass
class CrossingResult:
    """Outcome of an epsilon-crossing search on a window."""

    crossed: bool
    tau_next: float
    crossing_index_in_window: Optional[int]
    err_at_crossing: float
    trigger_reason: str  # "eps_crossed" | "reached_T" | "min_window_fallback"


def pointwise_error(
    u_data: torch.Tensor, u_pred: torch.Tensor, dims: Tuple[int, ...] = (0, 1)
) -> np.ndarray:
    """Euclidean error per (time, trajectory).

    Args:
        u_data, u_pred: tensors of shape (N_t, N_traj, d).
        dims: which of the first d dimensions to include in the Euclidean norm.
              For SA-NODE ODE demos we use dims=(0, 1); for transport the
              density channel is handled separately.

    Returns:
        ndarray of shape (N_t, N_traj).
    """
    if u_data.shape != u_pred.shape:
        raise ValueError(f"shape mismatch {u_data.shape} vs {u_pred.shape}")
    diff = (u_pred - u_data).detach().cpu().numpy()
    sel = diff[..., list(dims)]
    return np.sqrt((sel ** 2).sum(axis=-1))


def reduce_error_series(
    err: np.ndarray, criterion: str = "max"
) -> np.ndarray:
    """Collapse the trajectory axis of a (N_t, N_traj) error array.

    `criterion='max'` matches the sup-over-initial-conditions norm used in
    Theorem 2.1 (Theorem 2.3 of [LLLZ24]); `'mean'` matches the existing
    `calculate_error_ODE` helper of [LLLZ24].
    """
    if err.ndim != 2:
        raise ValueError("expected err of shape (N_t, N_traj)")
    if criterion == "max":
        return err.max(axis=1)
    if criterion == "mean":
        return err.mean(axis=1)
    raise ValueError(f"unknown criterion '{criterion}'")


def detect_first_crossing(
    t_global: torch.Tensor,
    err_series: np.ndarray,
    eps: float,
    t_window_start: float,
    min_window_length: float,
    absolute_t_end: float,
) -> CrossingResult:
    """Find the smallest global time `tau_next` at which `err_series` > eps.

    Args:
        t_global: 1D tensor of global times for the current window forecast,
                  starting at `t_window_start`.
        err_series: 1D array of reduced errors on the same grid.
        eps: threshold.
        t_window_start: global time at which the window starts (=tau_k).
        min_window_length: enforced lower bound on `tau_next - t_window_start`
                           (in global-time units).
        absolute_t_end: the horizon `T_total`; if no crossing found, the
                        window extends to this value.

    Returns:
        CrossingResult.
    """
    t_np = t_global.detach().cpu().numpy().astype(float)
    if t_np.shape[0] != err_series.shape[0]:
        raise ValueError(
            f"time grid length {t_np.shape[0]} != error length {err_series.shape[0]}"
        )
    if abs(t_np[0] - t_window_start) > 1e-6:
        raise ValueError(
            f"first t ({t_np[0]}) must equal window start ({t_window_start})"
        )

    crossings = np.where(err_series > eps)[0]
    if crossings.size == 0:
        return CrossingResult(
            crossed=False,
            tau_next=float(absolute_t_end),
            crossing_index_in_window=None,
            err_at_crossing=float(err_series.max()),
            trigger_reason="reached_T",
        )
    idx = int(crossings[0])
    tau = float(t_np[idx])
    if tau - t_window_start < min_window_length:
        # advance to the minimum-length boundary
        min_t = t_window_start + min_window_length
        later = np.where(t_np >= min_t - 1e-9)[0]
        if later.size == 0:
            return CrossingResult(
                crossed=False,
                tau_next=float(absolute_t_end),
                crossing_index_in_window=None,
                err_at_crossing=float(err_series.max()),
                trigger_reason="reached_T",
            )
        idx = int(later[0])
        tau = float(t_np[idx])
        return CrossingResult(
            crossed=True,
            tau_next=tau,
            crossing_index_in_window=idx,
            err_at_crossing=float(err_series[idx]),
            trigger_reason="min_window_fallback",
        )
    return CrossingResult(
        crossed=True,
        tau_next=tau,
        crossing_index_in_window=idx,
        err_at_crossing=float(err_series[idx]),
        trigger_reason="eps_crossed",
    )


class ErrorMonitor:
    """Wrap a MPCSANODE and evaluate errors on a reference dataset.

    Kept intentionally stateless: the model and data are passed in at call
    time; only hyper-parameters are bound to the instance.
    """

    def __init__(
        self,
        eps: float,
        criterion: str = "max",
        state_dims: Tuple[int, ...] = (0, 1),
    ) -> None:
        self.eps = float(eps)
        self.criterion = criterion
        self.state_dims = tuple(state_dims)

    def window_error(
        self,
        window,
        t_global: torch.Tensor,
        u_data: torch.Tensor,
    ) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
        """Compute (err_pointwise, err_reduced, pred) for a single window
        forecast starting at t_global[0] with IC = u_data[0]."""
        with torch.no_grad():
            pred = window.trajectory_global(
                u0=u_data[0], eval_times_global=t_global, include_initial=True
            )
        err_full = pointwise_error(u_data, pred, dims=self.state_dims)
        err_red = reduce_error_series(err_full, criterion=self.criterion)
        return err_full, err_red, pred

    def find_tau_next(
        self,
        window,
        t_global: torch.Tensor,
        u_data: torch.Tensor,
        min_window_length: float,
        absolute_t_end: float,
    ) -> CrossingResult:
        _, err_red, _ = self.window_error(window, t_global, u_data)
        return detect_first_crossing(
            t_global=t_global,
            err_series=err_red,
            eps=self.eps,
            t_window_start=float(t_global[0].item()),
            min_window_length=min_window_length,
            absolute_t_end=absolute_t_end,
        )
