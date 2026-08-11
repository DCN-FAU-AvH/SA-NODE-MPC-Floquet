"""Monolithic baselines for a fair comparison in the paper.

Two baselines are wrapped behind a uniform API:

  * ``MonolithicSANODE``   — a single `SANODE` trained on the entire
                             horizon `[0, T]`. Matches the reference model
                             the reference SA-NODE implementation of [LLLZ24] one-to-one;
                             this is the class whose error blows up like
                             `e^{LT}` ([LLLZ24, Remark 2.6]).
  * ``MonolithicNeuralODE`` — a single `NeuralODE` from
                             the reference NODE implementation of [LLLZ24]:
                             a time-independent single-hidden-layer MLP
                             field (not SA), trained identically. Included as a second baseline to
                             separate "single-model" effects from
                             "SA-NODE vs plain NODE" effects.

Both support the same interface as `MPCSANODE.trajectory_predicted`, so
the evaluation pipelines treat the three models interchangeably.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler

from .models.neural_odes import NeuralODE
from .models.sa_nodes import SANODE


def _barron_regularizer(model: nn.Module) -> torch.Tensor:
    """Two-branch Barron seminorm (identical to `training.py:93-94`)."""
    w1_1 = model.fc1_time_1.weight
    w1_2 = model.fc1_time_2.weight
    w2_1 = model.fc3_time_1.weight
    w2_2 = model.fc3_time_2.weight
    a = (w1_1 ** 2 + w1_2 ** 2).sum(dim=1).sqrt()
    b = (w2_1 ** 2 + w2_2 ** 2).t().sum(dim=1).sqrt()
    return (a * b).sum()


def _train_monolithic(
    *,
    model: nn.Module,
    data_t: torch.Tensor,
    data_u: torch.Tensor,
    epochs: int,
    lr: float,
    lr_step_size: int,
    lr_gamma: float,
    lambda_reg: float,
    fit_weight: float,
    use_barron: bool,
    log_every: int,
    log_prefix: str,
) -> float:
    u0 = data_u[0]
    u_target = data_u[1:]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = lr_scheduler.StepLR(
        optimizer, step_size=lr_step_size, gamma=lr_gamma
    )
    mse = nn.MSELoss()
    last = float("inf")
    for epoch in range(epochs):
        traj = model.integrate(u0, eval_times=data_t)
        fit = fit_weight * mse(traj, u_target)
        reg = _barron_regularizer(model) if use_barron else torch.tensor(0.0)
        loss = fit + lambda_reg * reg
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        last = float(loss.item())
        if (epoch + 1) % log_every == 0:
            print(f"[{log_prefix}] epoch {epoch+1}/{epochs} loss={last:.3e}")
    return last


class MonolithicSANODE:
    """Single SA-NODE on `[0, T]` trained with the same recipe as SINUM."""

    def __init__(
        self,
        *,
        device: torch.device,
        data_dim: int,
        hidden_dim: int,
        T: float,
        time_steps: int,
        non_linearity: str = "relu",
    ) -> None:
        self.model = SANODE(
            device=device,
            data_dim=data_dim,
            hidden_dim=hidden_dim,
            output_dim=2,
            non_linearity=non_linearity,
            adjoint=False,
            T=T,
            time_steps=time_steps,
        )
        self.T = T

    def train(
        self,
        *,
        data_t: torch.Tensor,
        data_u: torch.Tensor,
        epochs: int,
        lr: float = 1e-3,
        lr_step_size: int = 1000,
        lr_gamma: float = 0.8,
        lambda_reg: float = 1e-4,
        fit_weight: float = 100.0,
        log_every: int = 1000,
    ) -> float:
        return _train_monolithic(
            model=self.model,
            data_t=data_t,
            data_u=data_u,
            epochs=epochs,
            lr=lr,
            lr_step_size=lr_step_size,
            lr_gamma=lr_gamma,
            lambda_reg=lambda_reg,
            fit_weight=fit_weight,
            use_barron=True,
            log_every=log_every,
            log_prefix="monolithic-SANODE",
        )

    @torch.no_grad()
    def trajectory(
        self, u0: torch.Tensor, eval_times: torch.Tensor, include_initial: bool = True
    ) -> torch.Tensor:
        traj_body = self.model.integrate(u0, eval_times=eval_times)
        if include_initial:
            return torch.cat([u0.unsqueeze(0), traj_body], dim=0)
        return traj_body

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


class MonolithicNeuralODE:
    """Plain NeuralODE baseline (piecewise weights in time, no SA structure)."""

    def __init__(
        self,
        *,
        device: torch.device,
        data_dim: int,
        hidden_dim: int,
        T: float,
        time_steps: int,
        non_linearity: str = "relu",
    ) -> None:
        self.model = NeuralODE(
            device=device,
            data_dim=data_dim,
            hidden_dim=hidden_dim,
            output_dim=2,
            non_linearity=non_linearity,
            adjoint=False,
            T=T,
            time_steps=time_steps,
        )
        self.T = T

    def train(
        self,
        *,
        data_t: torch.Tensor,
        data_u: torch.Tensor,
        epochs: int,
        lr: float = 1e-3,
        lr_step_size: int = 1000,
        lr_gamma: float = 0.8,
        lambda_reg: float = 0.0,
        fit_weight: float = 100.0,
        log_every: int = 1000,
    ) -> float:
        return _train_monolithic(
            model=self.model,
            data_t=data_t,
            data_u=data_u,
            epochs=epochs,
            lr=lr,
            lr_step_size=lr_step_size,
            lr_gamma=lr_gamma,
            lambda_reg=lambda_reg,
            fit_weight=fit_weight,
            use_barron=False,
            log_every=log_every,
            log_prefix="monolithic-NODE",
        )

    @torch.no_grad()
    def trajectory(
        self, u0: torch.Tensor, eval_times: torch.Tensor, include_initial: bool = True
    ) -> torch.Tensor:
        traj_body = self.model.integrate(u0, eval_times=eval_times)
        if include_initial:
            return torch.cat([u0.unsqueeze(0), traj_body], dim=0)
        return traj_body

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())
