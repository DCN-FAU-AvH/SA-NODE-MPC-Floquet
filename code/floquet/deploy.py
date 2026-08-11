"""Autonomous long-horizon deployment of a trained periodic SA-NODE.

The model is integrated CONTINUOUSLY over [0, K T_hat] with fixed-step RK4
and no time resets (the field is exactly T_hat-periodic by construction).
Integration proceeds period-by-period only as a memory/explosion guard; the
time variable is global throughout.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import torch

from common.systems import reference_trajectory


@torch.no_grad()
def rollout(
    model,
    x0: np.ndarray,
    n_periods: int,
    n_pts_per_period: int = 101,
    explosion_radius: float = 50.0,
) -> Dict:
    """Integrate the learned flow from x0 for n_periods periods.

    Returns dict with 't' (N,), 'x' (N, d), 'exploded' (bool), where
    N = n_periods * (n_pts_per_period - 1) + 1.
    """
    T = model.T_hat
    x = torch.tensor(np.asarray(x0, dtype=np.float32)[None, :], device=model.device)
    chunks = []
    exploded = False
    # Linear-encoding models (ablation arm) reset the clock each period,
    # matching the deployment protocol of the original architecture; the
    # periodic encoding integrates in absolute time with no resets.
    periodic = getattr(model, "encoding", "periodic") == "periodic"
    for k in range(n_periods):
        t_lo = k * T if periodic else 0.0
        ts = torch.linspace(t_lo, t_lo + T, n_pts_per_period)
        sol = model.integrate(x, ts)          # (n_pts, 1, d)
        chunk = sol[:, 0, :].cpu().numpy()
        chunks.append(chunk if k == 0 else chunk[1:])
        x = sol[-1]
        if not torch.isfinite(x).all() or float(x.norm()) > explosion_radius:
            exploded = True
            last = chunk[-1]
            remaining = n_periods - k - 1
            if remaining > 0:
                chunks.append(np.tile(last, (remaining * (n_pts_per_period - 1), 1)))
            break
    xs = np.vstack(chunks)
    ts = np.linspace(0.0, n_periods * T, n_periods * (n_pts_per_period - 1) + 1)
    return {"t": ts, "x": xs.astype(np.float64), "exploded": exploded}


def deploy_errors(
    model,
    rhs: Callable,
    x0: np.ndarray,
    n_periods: int,
    n_pts_per_period: int = 101,
    period_for_strobe: float | None = None,
) -> Dict:
    """Continuous + stroboscopic errors against the scipy reference flow.

    period_for_strobe defaults to the model's T_hat (deployment clock).
    """
    out = rollout(model, x0, n_periods, n_pts_per_period)
    ref = reference_trajectory(rhs, x0, out["t"], rtol=1e-11, atol=1e-13)
    err = np.linalg.norm(out["x"] - ref, axis=1)
    strobe_idx = np.arange(n_periods + 1) * (n_pts_per_period - 1)
    return {
        "t": out["t"],
        "err": err,
        "strobe_k": np.arange(n_periods + 1),
        "strobe_err": err[strobe_idx],
        "sup_err": float(np.nanmax(err)),
        "final_err": float(err[-1]),
        "exploded": bool(out["exploded"]),
    }
