"""MPCTrainer: adaptive receding-horizon training loop for MPCSANODE.

The outer while-loop grows the composite model one window at a time; the
inner Adam loop trains each window against the data restricted to the
remaining horizon. Transfer learning is realised by `state_dict` copy from
the previous window.

The regularizer expression below matches the Barron seminorm block at
the extended Barron regularizer of [LLLZ24, Sec. 4], adapted so it is evaluated on the
*current* window only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler

from .error_monitor import ErrorMonitor, CrossingResult
from .mpc_sanode import MPCSANODE
from .window_sanode import WindowSANODE


@dataclass
class WindowDiagnostics:
    index: int
    t_start: float
    t_end: float
    window_length: float
    epochs_run: int
    final_loss: float
    err_Linfty_in_window: float
    eps_used: float
    tau_trigger_reason: str
    seed: int
    wall_time_sec: float


@dataclass
class MPCTrainingResult:
    model: MPCSANODE
    per_window: List[WindowDiagnostics] = field(default_factory=list)
    total_wall_time: float = 0.0

    def as_rows(self) -> List[Dict]:
        return [vars(d) for d in self.per_window]


# ---------------------------------------------------------------------- #
#  Loss components                                                       #
# ---------------------------------------------------------------------- #


def barron_regularizer(window: WindowSANODE) -> torch.Tensor:
    """Barron seminorm of the current window.

    Reproduces the extended Barron seminorm of [LLLZ24, Sec. 4]:
    sum_j ( (w1^1_j^2 + w1^2_j^2)^(1/2) * (w2^1_j^2 + w2^2_j^2)^(1/2) ).
    """
    w1_1 = window.fc1_time_1.weight
    w1_2 = window.fc1_time_2.weight
    w2_1 = window.fc3_time_1.weight
    w2_2 = window.fc3_time_2.weight
    a = (w1_1 ** 2 + w1_2 ** 2).sum(dim=1).sqrt()
    b = (w2_1 ** 2 + w2_2 ** 2).t().sum(dim=1).sqrt()
    return (a * b).sum()


def l1_regularizer(window: WindowSANODE) -> torch.Tensor:
    return sum(p.abs().sum() for p in window.parameters())


# ---------------------------------------------------------------------- #
#  The trainer                                                           #
# ---------------------------------------------------------------------- #


class MPCTrainer:
    """Adaptive receding-horizon trainer for MPCSANODE.

    The driver of Algorithm 3.1 of the paper. Data-IC multiple shooting is
    assumed: each window is trained with its IC taken from `data_u` at the
    corresponding switch time (see Theorem 3.5).
    """

    def __init__(
        self,
        *,
        device: torch.device,
        data_t: torch.Tensor,
        data_u: torch.Tensor,
        hidden_dim: int,
        eps: float,
        eps_criterion: str = "max",
        non_linearity: str = "relu",
        adjoint: bool = False,
        lr: float = 1e-3,
        lr_step_size: int = 1000,
        lr_gamma: float = 0.8,
        reg: str = "barron",
        lambda_reg: float = 1e-4,
        lambda_cont: float = 0.0,
        fit_weight: float = 100.0,
        warm_start: bool = True,
        reset_optimizer: bool = True,
        max_epochs_per_window: int = 10000,
        min_window_steps: int = 5,
        max_segments: int = 20,
        train_horizon_cap: Optional[float] = None,
        seed: int = 42,
        log_every: int = 1000,
        save_dir: Optional[str] = None,
    ) -> None:
        if data_t.ndim != 1:
            raise ValueError("data_t must be 1D")
        if data_u.ndim != 3:
            raise ValueError("data_u must have shape (N_t, N_traj, d)")
        if data_u.shape[0] != data_t.shape[0]:
            raise ValueError("data_t and data_u have inconsistent lengths")
        self.device = device
        self.data_t = data_t.to(device)
        self.data_u = data_u.to(device)
        self.N_t = int(self.data_t.shape[0])
        self.dt = float((self.data_t[1] - self.data_t[0]).item())
        self.T_total = float(self.data_t[-1].item())
        self.data_dim = int(self.data_u.shape[2])

        self.hidden_dim = int(hidden_dim)
        self.eps = float(eps)
        self.eps_criterion = eps_criterion
        self.non_linearity = non_linearity
        self.adjoint = adjoint
        self.lr = lr
        self.lr_step_size = int(lr_step_size)
        self.lr_gamma = float(lr_gamma)
        self.reg = reg
        self.lambda_reg = float(lambda_reg)
        self.lambda_cont = float(lambda_cont)
        self.fit_weight = float(fit_weight)
        self.warm_start = bool(warm_start)
        self.reset_optimizer = bool(reset_optimizer)
        self.max_epochs_per_window = int(max_epochs_per_window)
        self.min_window_steps = int(min_window_steps)
        self.max_segments = int(max_segments)
        self.train_horizon_cap = (
            float(train_horizon_cap) if train_horizon_cap is not None else None
        )
        if self.train_horizon_cap is not None and self.train_horizon_cap <= 0.0:
            raise ValueError("train_horizon_cap must be positive")
        self.seed = int(seed)
        self.log_every = int(log_every)
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        self.monitor = ErrorMonitor(eps=eps, criterion=eps_criterion)

    # ------------------------------------------------------------------ #
    #  Public API                                                        #
    # ------------------------------------------------------------------ #

    def train(self) -> MPCTrainingResult:
        model = MPCSANODE(
            device=self.device,
            data_dim=self.data_dim,
            hidden_dim=self.hidden_dim,
            T_total=self.T_total,
            time_steps_per_window=self.N_t,  # refined per window; see _train_window
            non_linearity=self.non_linearity,
            adjoint=self.adjoint,
        )
        result = MPCTrainingResult(model=model)
        t0_total = time.time()

        t_left = 0.0
        idx_left = 0
        prev_window: Optional[WindowSANODE] = None
        k = 0

        while idx_left < self.N_t - 1 and k < self.max_segments:
            t_slice_full = self.data_t[idx_left:]
            u_slice_full = self.data_u[idx_left:]
            t_right_full = float(self.data_t[-1].item())
            min_window_length = self.min_window_steps * self.dt

            # Training-horizon cap (Plan-1 MPC-style): training loss uses only
            # [t_left, min(t_left + H, T)] instead of the full remaining data.
            # Detection of tau_next is done on the full remaining interval
            # after expanding the window back to [t_left, T].
            if self.train_horizon_cap is not None:
                t_train_end = min(t_left + self.train_horizon_cap, t_right_full)
                idx_train_end = self._nearest_data_index(t_train_end)
                idx_train_end = max(
                    idx_train_end, idx_left + self.min_window_steps
                )
                idx_train_end = min(idx_train_end, self.N_t - 1)
                t_train_end = float(self.data_t[idx_train_end].item())
            else:
                idx_train_end = self.N_t - 1
                t_train_end = t_right_full

            t_slice_train = self.data_t[idx_left : idx_train_end + 1]
            u_slice_train = self.data_u[idx_left : idx_train_end + 1]

            # seed per window
            seed_k = self.seed + k
            torch.manual_seed(seed_k)
            np.random.seed(seed_k)

            window = model.append_window(
                t_start=t_left,
                t_end=t_train_end,
                init_from=prev_window if self.warm_start else None,
                time_steps=int(t_slice_train.shape[0]),
            )

            start_t = time.time()
            final_loss, epochs_run = self._train_window(
                window, t_slice_train, u_slice_train
            )

            # Expand the trained window back to [t_left, T] for detection,
            # preserving parameters (the SA-NODE vector field is defined for
            # all local times; the rebuild only changes the Euler integration
            # grid length).
            if t_train_end < t_right_full - 1e-9:
                self._resize_last_window(model, t_right_full)

            crossing = self.monitor.find_tau_next(
                window=model.windows[-1],
                t_global=t_slice_full,
                u_data=u_slice_full,
                min_window_length=min_window_length,
                absolute_t_end=self.T_total,
            )
            wall = time.time() - start_t

            # shrink window to actual [t_left, tau_next]
            if crossing.tau_next < t_right_full - 1e-9:
                self._resize_last_window(model, crossing.tau_next)

            idx_right = self._nearest_data_index(crossing.tau_next)
            err_full, err_red, _ = self.monitor.window_error(
                window=window,
                t_global=self.data_t[idx_left: idx_right + 1],
                u_data=self.data_u[idx_left: idx_right + 1],
            )
            err_Linfty_in_window = float(err_red.max())

            diag = WindowDiagnostics(
                index=k,
                t_start=t_left,
                t_end=float(model.switch_times[-1]),
                window_length=float(model.switch_times[-1]) - t_left,
                epochs_run=epochs_run,
                final_loss=final_loss,
                err_Linfty_in_window=err_Linfty_in_window,
                eps_used=self.eps,
                tau_trigger_reason=crossing.trigger_reason,
                seed=seed_k,
                wall_time_sec=wall,
            )
            result.per_window.append(diag)

            if self.save_dir is not None:
                torch.save(
                    {
                        "window_index": k,
                        "state_dict": window.state_dict(),
                        "t_start": diag.t_start,
                        "t_end": diag.t_end,
                        "final_loss": final_loss,
                        "err_Linfty_in_window": err_Linfty_in_window,
                        "seed": seed_k,
                    },
                    self.save_dir / f"window_{k:02d}.pt",
                )

            # advance
            t_left = float(model.switch_times[-1])
            idx_left = idx_right
            prev_window = window
            k += 1

            if t_left >= self.T_total - 1e-6:
                break

        result.total_wall_time = time.time() - t0_total
        return result

    # ------------------------------------------------------------------ #
    #  Inner training loop                                               #
    # ------------------------------------------------------------------ #

    def _train_window(
        self,
        window: WindowSANODE,
        t_slice_global: torch.Tensor,
        u_slice: torch.Tensor,
    ) -> tuple[float, int]:
        t_local = t_slice_global - t_slice_global[0]
        u0 = u_slice[0]
        u_target = u_slice[1:]

        optimizer = torch.optim.Adam(window.parameters(), lr=self.lr)
        scheduler = lr_scheduler.StepLR(
            optimizer, step_size=self.lr_step_size, gamma=self.lr_gamma
        )
        mse = nn.MSELoss()
        last_loss = float("inf")

        for epoch in range(self.max_epochs_per_window):
            # forward on local-time grid; compute Euler step from window length
            traj = window.integrate(u0, eval_times=t_local)
            if self.reg == "barron":
                reg = barron_regularizer(window)
            elif self.reg == "l1":
                reg = l1_regularizer(window)
            else:
                reg = torch.tensor(0.0, device=self.device)

            fit = self.fit_weight * mse(traj, u_target)
            loss = fit + self.lambda_reg * reg
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            last_loss = float(loss.item())
            if (epoch + 1) % self.log_every == 0:
                print(
                    f"[window {window.t_start:.3f}-{window.t_end:.3f}] "
                    f"epoch {epoch+1}/{self.max_epochs_per_window} "
                    f"loss={last_loss:.3e}"
                )
        return last_loss, self.max_epochs_per_window

    # ------------------------------------------------------------------ #
    #  Helpers                                                           #
    # ------------------------------------------------------------------ #

    def _resize_last_window(self, model: MPCSANODE, new_t_end: float) -> None:
        """Rebuild the last window on [t_start, new_t_end], preserving parameters.

        Used to both shrink (commit to tau_next after detection) and expand
        (enlarge a capped training window so the Euler grid covers the full
        [t_left, T] during detection). Keeps the Euler step size equal to the
        data grid dt by setting time_steps so that dt stays constant.
        """
        w_old: WindowSANODE = model.windows[-1]  # type: ignore[assignment]
        new_length = float(new_t_end) - float(w_old.t_start)
        new_time_steps = max(2, int(round(new_length / self.dt)) + 1)
        w_new = WindowSANODE(
            device=self.device,
            data_dim=self.data_dim,
            hidden_dim=self.hidden_dim,
            t_start=w_old.t_start,
            t_end=new_t_end,
            time_steps=new_time_steps,
            output_dim=w_old.output_dim,
            non_linearity=self.non_linearity,
            adjoint=self.adjoint,
        )
        w_new.copy_parameters_from(w_old)
        model.windows[-1] = w_new
        new_times = model.switch_times.clone()
        new_times[-1] = torch.tensor(new_t_end, device=new_times.device)
        model.switch_times = new_times

    def _nearest_data_index(self, t: float) -> int:
        arr = self.data_t.detach().cpu().numpy()
        return int(np.argmin(np.abs(arr - t)))
