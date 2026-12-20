"""Observation-free deployment of the periodic field in the eight-period comparison."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


@torch.no_grad()
def rollout(
    model,
    x0: np.ndarray,
    n_periods: int,
    n_pts_per_period: int = 101,
    explosion_radius: float = 50.0,
) -> Dict:
    """Integrate the learned flow from x0 for n_periods periods.

    Returns dict with 't' (N,), 'x' (N, d), where
    N = n_periods * (n_pts_per_period - 1) + 1.
    """
    T = model.T_hat
    x = torch.tensor(np.asarray(x0, dtype=np.float32)[None, :], device=model.device)
    chunks = []
    for k in range(n_periods):
        t_lo = k * T
        ts = torch.linspace(t_lo, t_lo + T, n_pts_per_period)
        sol = model.integrate(x, ts)  # (n_pts, 1, d)
        chunk = sol[:, 0, :].cpu().numpy()
        chunks.append(chunk if k == 0 else chunk[1:])
        x = sol[-1]
        if not torch.isfinite(sol).all() or float(x.norm()) > explosion_radius:
            raise FloatingPointError(f"Periodic deployment failed in period {k + 1}")
    xs = np.vstack(chunks)
    ts = np.linspace(0.0, n_periods * T, n_periods * (n_pts_per_period - 1) + 1)
    return {"t": ts, "x": xs.astype(np.float64)}
