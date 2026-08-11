"""MPCSANODE: composite NODE made of piecewise SA-NODE blocks.

The model holds a `ModuleList` of `WindowSANODE` blocks and a buffer of switch
times `0 = tau_0 < tau_1 < ... < tau_N = T`. Block k is active on
`[tau_k, tau_{k+1}]`.

Two modes of evaluation:

1. `trajectory_data_ic(u_data, t_eval)` — **training / error diagnostics**.
   The IC at each switch time `tau_k` is taken from the *training data* at
   that time. This is the multiple-shooting formulation used in Theorem 3.5
   of the paper: windows are decoupled, so the composite error is the
   maximum over windows rather than a sum.

2. `trajectory_predicted(u0, t_eval)` — **inference on a novel IC**.
   No data is available at `tau_k > 0`, so the IC of block k+1 is the
   composite prediction at `tau_k`. This is the classical single-shooting
   behaviour; the error bound then contains the global exp(LT) factor
   (Proposition 3.7 of the paper).
"""

from __future__ import annotations

from typing import List, Optional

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
            raise ValueError(
                f"window [{t_start}, {t_end}] exceeds [0, {self.T_total}]"
            )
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
            time_steps=int(time_steps) if time_steps is not None else self.time_steps_per_window,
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
    #  Window-index utilities
    # ------------------------------------------------------------------ #

    def window_of(self, t: float, tol: float = 1e-6) -> int:
        """Return the window index k such that t in [tau_k, tau_{k+1}].

        Boundary times belong to the earlier window except t = 0 (belongs to
        window 0) and t = T (belongs to window N-1).
        """
        if self.num_windows() == 0:
            raise RuntimeError("MPCSANODE has no windows yet")
        taus = self.switch_times.detach().cpu().numpy()
        if t < taus[0] - tol or t > taus[-1] + tol:
            raise ValueError(f"t={t} is outside [{taus[0]}, {taus[-1]}]")
        for k in range(self.num_windows()):
            if t <= taus[k + 1] + tol:
                return k
        return self.num_windows() - 1

    # ------------------------------------------------------------------ #
    #  Training-time evaluation (data-IC multiple shooting)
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
        """Composite with the left-limit convention at interior switch times.

        :meth:`trajectory_data_ic` is the deployed composite: at an interior
        switch time the next window has already reset to the data, so the
        stored value there is exact and the error is zero.  The error of the
        composite over ``[0, T]`` is therefore NOT the maximum of that array:
        on ``I_k = [tau_k, tau_{k+1})`` the governing window is ``k``, and the
        supremum over the half-open interval is the left limit at
        ``tau_{k+1}``, which the reset overwrites.

        This method keeps that left limit, so that the maximum of the
        resulting error series equals ``max_k eps_k^win``, the quantity
        Assumption 3.4 constrains and Theorem 3.5 bounds.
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
    #  Inference-time evaluation (predicted-IC single shooting)
    # ------------------------------------------------------------------ #

    def trajectory_predicted(
        self,
        u0: torch.Tensor,
        eval_times: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate on a novel IC `u0` at t=0.

        Args:
            u0: initial state, shape (N_traj, d) or (d,).
            eval_times: 1D global times, must start at 0.

        Returns:
            Trajectory of shape (len(eval_times), *u0.shape) with `out[0]=u0`.
        """
        if eval_times.ndim != 1:
            raise ValueError("eval_times must be 1D")
        if abs(float(eval_times[0].item())) > 1e-6:
            raise ValueError("eval_times[0] must equal 0")
        squeeze = False
        if u0.ndim == 1:
            u0 = u0.unsqueeze(0)
            squeeze = True
        out_list: List[torch.Tensor] = [u0.clone()]
        taus = self.switch_times.detach().cpu().numpy()
        current_state = u0
        current_time = 0.0
        for k in range(self.num_windows()):
            hi = float(taus[k + 1])
            mask = (eval_times > current_time + 1e-9) & (eval_times <= hi + 1e-6)
            idxs = torch.nonzero(mask, as_tuple=False).flatten().tolist()
            if not idxs:
                # no eval point in this window; still advance state to tau_{k+1}
                t_bdry = torch.tensor(
                    [current_time, hi], device=eval_times.device, dtype=eval_times.dtype
                )
                adv = self.windows[k].integrate_global(current_state, t_bdry)
                current_state = adv[0]
                current_time = hi
                continue
            t_window_global = torch.cat(
                [
                    torch.tensor([current_time], device=eval_times.device, dtype=eval_times.dtype),
                    eval_times[idxs],
                ]
            )
            traj = self.windows[k].integrate_global(current_state, t_window_global)
            for j, _ in enumerate(idxs):
                out_list.append(traj[j])
            current_state = traj[-1]
            current_time = float(t_window_global[-1].item())
        traj_full = torch.stack(out_list, dim=0)
        if squeeze:
            traj_full = traj_full.squeeze(1)
        return traj_full

    # ------------------------------------------------------------------ #
    #  Bookkeeping
    # ------------------------------------------------------------------ #

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def per_window_parameters(self) -> int:
        if self.num_windows() == 0:
            return 0
        return sum(p.numel() for p in self.windows[0].parameters())

    def summary(self) -> str:
        taus = [float(t) for t in self.switch_times]
        return (
            f"MPCSANODE(N={self.num_windows()}, T_total={self.T_total:.3f}, "
            f"hidden_dim={self.hidden_dim}, "
            f"switch_times=[{', '.join(f'{t:.3f}' for t in taus)}], "
            f"per_window_params={self.per_window_parameters()}, "
            f"total_params={self.total_parameters()})"
        )
