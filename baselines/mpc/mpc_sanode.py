"""Original window composite with data resets and explicit left limits."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .window_sanode import WindowSANODE


class MPCSANODE(nn.Module):
    """Composite receding-horizon SA-NODE."""

    def __init__(
        self,
        device: torch.device,
        data_dim: int,
        hidden_dim: int,
        T_total: float,
        time_steps_per_window: int,
        output_dim: int = 2,
        non_linearity: str = "relu",
        adjoint: bool = False,
    ) -> None:
        super().__init__()
        self.device = device
        self.data_dim = data_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.non_linearity = non_linearity
        self.adjoint = adjoint
        self.T_total = float(T_total)
        self.time_steps_per_window = int(time_steps_per_window)

        self.windows: nn.ModuleList = nn.ModuleList()
        self.register_buffer(
            "switch_times",
            torch.zeros(1, dtype=torch.float32, device=device),
        )

    # ------------------------------------------------------------------ #
    #  Growing the composite
    # ------------------------------------------------------------------ #

    def append_window(
        self,
        t_start: float,
        t_end: float,
        init_from: Optional[WindowSANODE] = None,
        time_steps: Optional[int] = None,
    ) -> WindowSANODE:
        """Create a new WindowSANODE on [t_start, t_end], optionally
        warm-starting from `init_from` (parameter copy).

        If `time_steps` is given, the window uses that Euler step count; else
        it defaults to `time_steps_per_window` set at construction time.
        """
        if t_start < 0.0 or t_end > self.T_total + 1e-6:
            raise ValueError(f"window [{t_start}, {t_end}] exceeds [0, {self.T_total}]")
        if len(self.windows) > 0 and abs(t_start - float(self.switch_times[-1])) > 1e-6:
            raise ValueError(
                f"t_start={t_start} does not meet previous end "
                f"{float(self.switch_times[-1])}"
            )
        w = WindowSANODE(
            device=self.device,
            data_dim=self.data_dim,
            hidden_dim=self.hidden_dim,
            t_start=t_start,
            t_end=t_end,
            time_steps=int(time_steps)
            if time_steps is not None
            else self.time_steps_per_window,
            output_dim=self.output_dim,
            non_linearity=self.non_linearity,
            adjoint=self.adjoint,
        )
        if init_from is not None:
            w.copy_parameters_from(init_from)
        self.windows.append(w)
        new_times = torch.cat(
            [self.switch_times, torch.tensor([float(t_end)], device=self.device)]
        )
        self.switch_times = new_times
        return w

    def num_windows(self) -> int:
        return len(self.windows)

    # ------------------------------------------------------------------ #
    def trajectory_data_ic(
        self,
        data_t: torch.Tensor,
        data_u: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the composite using data-ICs at each switch time.

        Args:
            data_t: global times of shape (N_t,) with t[0] = 0.
            data_u: data snapshots of shape (N_t, N_traj, d).

        Returns:
            Tensor of shape (N_t, N_traj, d) with `out[0] = data_u[0]` and
            `out[i]` the composite prediction at `data_t[i]`.
        """
        if data_t.ndim != 1:
            raise ValueError("data_t must be 1D")
        if data_u.ndim != 3 or data_u.shape[0] != data_t.shape[0]:
            raise ValueError("data_u must have shape (N_t, N_traj, d)")
        out = torch.zeros_like(data_u)
        out[0] = data_u[0]
        taus = self.switch_times.detach().cpu().numpy()
        for k in range(self.num_windows()):
            lo = float(taus[k])
            hi = float(taus[k + 1])
            mask = (data_t >= lo - 1e-6) & (data_t <= hi + 1e-6)
            idxs = torch.nonzero(mask, as_tuple=False).flatten().tolist()
            if len(idxs) < 2:
                continue
            t_window = data_t[idxs]
            u0 = data_u[idxs[0]]
            traj = self.windows[k].trajectory_global(
                u0=u0,
                eval_times_global=t_window,
                include_initial=True,
            )
            for j, ti in enumerate(idxs):
                out[ti] = traj[j]
        return out

    def trajectory_left_limit(
        self,
        data_t: torch.Tensor,
        data_u: torch.Tensor,
    ) -> torch.Tensor:
        """Keep the incoming prediction at each switch when computing peaks.

        The exact observation initializes the next window. Overwriting the
        preceding prediction with that observation can underestimate the peak.
        """
        out = self.trajectory_data_ic(data_t, data_u)
        taus = self.switch_times.detach().cpu().numpy()
        for k in range(self.num_windows()):
            lo, hi = float(taus[k]), float(taus[k + 1])
            mask = (data_t >= lo - 1e-6) & (data_t <= hi + 1e-6)
            idxs = torch.nonzero(mask, as_tuple=False).flatten().tolist()
            if len(idxs) < 2:
                continue
            traj = self.windows[k].trajectory_global(
                u0=data_u[idxs[0]],
                eval_times_global=data_t[idxs],
                include_initial=True,
            )
            # overwrite only the right endpoint, and only if it is interior
            if k < self.num_windows() - 1:
                out[idxs[-1]] = traj[-1]
        return out

    # ------------------------------------------------------------------ #
    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
