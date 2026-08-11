"""Floquet-certified SA-NODE training (Algorithm 4.1 of the paper).

Two conditions:
  A ("uncertified"):  L = w_fit * MSE(traj, data) + lambda * Barron
  B ("certified"):    L = A-loss + mu * relu(rho_T(Theta) - rho_*)^2

rho_T is evaluated along the model's own learned orbit gamma_Theta.  The
orbit samples are refreshed every `orbit_refresh` epochs (detached states);
between refreshes the divergence term remains differentiable in Theta.
While the learned flow is still unstable (early epochs), the true training
orbit is used as a fallback anchor set; the run records how long the
fallback was active.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .periodic_sanode import PeriodicSANODE
from .rho import learned_orbit, rho_certificate, rho_on_orbit


def barron_norm(model: PeriodicSANODE) -> torch.Tensor:
    """Barron seminorm of the two branches (matches the MPC regulariser)."""
    a = (model.fc1_time_1.weight ** 2 + model.fc1_time_2.weight ** 2).sum(1).sqrt()
    w = (model.fc3_time_1.weight ** 2 + model.fc3_time_2.weight ** 2).t().sum(1).sqrt()
    return (a * w).sum()


def train_floquet(
    *,
    device: torch.device,
    train_t: torch.Tensor,        # (N_t,) one period, from 0 to T_hat
    train_u: torch.Tensor,        # (N_t, 1, d) true orbit samples from base point
    T_hat: float,
    condition: str,               # "A" or "B"
    rho_star: float,
    mu_stab: float = 2.0,
    hidden_dim: int = 64,
    epochs: int = 1500,
    lr: float = 3e-3,
    lr_step: int = 400,
    lr_gamma: float = 0.7,
    fit_weight: float = 100.0,
    lambda_barron: float = 1e-4,
    orbit_refresh: int = 50,
    seed: int = 0,
    log_every: int = 300,
    encoding: str = "periodic",
    osc_points: Optional[torch.Tensor] = None,
    lambda_osc: float = 0.0,
    n_osc_phases: int = 8,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_t = int(train_t.shape[0])
    model = PeriodicSANODE(
        device=device, data_dim=train_u.shape[-1], hidden_dim=hidden_dim,
        T_hat=T_hat, time_steps_per_period=n_t, method="rk4",
        encoding=encoding,
    )
    anchor = train_u[0, 0]  # base point p on the true orbit

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, lr_step, lr_gamma)
    mse = nn.MSELoss()

    # orbit samples along which the divergence is integrated
    orbit_x = train_u[:, 0, :].to(device).float()      # fallback: true orbit
    orbit_t = train_t.to(device).float()
    fallback_epochs = 0

    best_score, best_state = float("inf"), None
    rho_hist, loss_hist = [], []
    t0 = time.time()

    for ep in range(epochs):
        if condition == "B" and ep % orbit_refresh == 0 and ep > 0:
            orb = learned_orbit(model, anchor, n_relax_periods=5, n_pts=n_t)
            if orb is not None:
                orbit_x, orbit_t = orb
            else:
                fallback_epochs += orbit_refresh

        traj = model.one_period_trajectory(train_u[0])   # (N_t, 1, d)
        l_fit = fit_weight * mse(traj, train_u.to(device))
        loss = l_fit + lambda_barron * barron_norm(model)

        if lambda_osc > 0.0 and osc_points is not None:
            # oscillation penalty: variance of the field over the phase
            # grid at fixed tube points (differentiable surrogate of eta)
            vals = []
            for j in range(n_osc_phases):
                tj = torch.full((osc_points.shape[0],),
                                float(j) * T_hat / n_osc_phases)
                phi = model.time_features(tj)
                pre1 = (osc_points @ model.fc1_time_1.weight.t()
                        + model.b_time_1(phi))
                pre2 = (osc_points @ model.fc1_time_2.weight.t()
                        + model.b_time_2(phi))
                f1 = torch.tanh(pre1) @ model.fc3_time_1.weight.t()
                f2 = torch.tanh(pre2) @ model.fc3_time_2.weight.t()
                vals.append(torch.cat([f1, f2], dim=1))
            F = torch.stack(vals)                      # (J, M, d)
            l_osc = ((F - F.mean(dim=0)) ** 2).sum(dim=2).mean()
            loss = loss + lambda_osc * l_osc

        rho_val = None
        if condition == "B":
            rho = rho_on_orbit(model, orbit_x, orbit_t)
            loss = loss + mu_stab * torch.relu(rho - rho_star) ** 2
            rho_val = float(rho.item())

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(loss):
            opt.step()
        sched.step()

        val = float(loss.item())
        loss_hist.append(val)
        rho_hist.append(rho_val if rho_val is not None else np.nan)
        if np.isfinite(val) and val < best_score:
            best_score = val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if (ep + 1) % log_every == 0:
            tag = f"rho={rho_val:.4f}" if rho_val is not None else "cond A"
            print(f"    ep {ep+1}/{epochs}  loss={val:.4f}  {tag}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    wall = time.time() - t0

    true_span = train_u[:, 0, :].max(dim=0).values - train_u[:, 0, :].min(dim=0).values
    rho_final = rho_certificate(
        model, anchor, reference_diameter=float(true_span.norm())
    )                                                   # on learned orbit
    with torch.no_grad():
        rho_true_orbit = float(
            rho_on_orbit(model, train_u[:, 0, :].to(device).float(),
                         train_t.to(device).float()).item()
        )
        final_fit = float(mse(model.one_period_trajectory(train_u[0]),
                              train_u.to(device)).item())

    return {
        "model": model,
        "condition": condition,
        "seed": seed,
        "rho_final": rho_final,               # None if the learned flow diverged
        "rho_on_true_orbit": rho_true_orbit,  # informational
        "final_fit_mse": final_fit,
        "fallback_epochs": fallback_epochs,
        "wall_time_sec": wall,
        "loss_hist": loss_hist,
        "rho_hist": rho_hist,
    }
