"""SA-NODE with exact periodic time encoding.

The architecture is the two-branch SA-NODE of Li-Liu-Liverani-Zuazua with a
single change: the scalar time input t is replaced by the encoding

    phi(t) = (sin(2 pi t / T_hat), cos(2 pi t / T_hat)),

so that the learned vector field satisfies f_Theta(x, t + T_hat) =
f_Theta(x, t) exactly.  Deployment therefore integrates continuously on
[0, K T_hat] with a fixed-step RK4 solver and no time resets.

The spatial Jacobian is unchanged by the encoding (only the bias input
changes), so the analytic divergence used by the Floquet loss carries over.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torchdiffeq import odeint


class PeriodicSANODE(nn.Module):
    """Two-branch SA-NODE, exactly T_hat-periodic in time.

    Branch i (i = 1, 2) produces the i-th component of the field:

        f_i(x, t) = W_i^T tanh(A_i x + B_i phi(t) + b_i),

    with A_i in R^{P x d}, W_i in R^{P}, B_i in R^{P x 2}, b_i in R^{P}.
    """

    def __init__(self, device, data_dim: int = 2, hidden_dim: int = 64,
                 T_hat: float = 2 * math.pi, time_steps_per_period: int = 101,
                 method: str = "rk4", encoding: str = "periodic"):
        super().__init__()
        assert encoding in ("periodic", "linear", "autonomous")
        self.device = device
        self.data_dim = data_dim
        self.hidden_dim = hidden_dim
        self.T_hat = float(T_hat)
        self.omega = 2.0 * math.pi / float(T_hat)
        self.time_steps_per_period = time_steps_per_period
        self.method = method
        self.encoding = encoding
        self.non_linearity = nn.Tanh()

        self.fc1_time_1 = nn.Linear(data_dim, hidden_dim, bias=False).to(device)
        self.fc1_time_2 = nn.Linear(data_dim, hidden_dim, bias=False).to(device)
        # time features: (sin, cos) for the periodic encoding, raw t for the
        # linear encoding of the original SA-NODE architecture (ablation arm),
        # and identically zero for the autonomous arm, which reduces the bias
        # branch to a trainable constant and makes f_Theta independent of t
        t_dim = 2 if encoding == "periodic" else 1
        self.b_time_1 = nn.Linear(t_dim, hidden_dim).to(device)
        self.b_time_2 = nn.Linear(t_dim, hidden_dim).to(device)
        self.fc3_time_1 = nn.Linear(hidden_dim, 1, bias=False).to(device)
        self.fc3_time_2 = nn.Linear(hidden_dim, 1, bias=False).to(device)

        for lay in (self.fc1_time_1, self.fc1_time_2, self.fc3_time_1,
                    self.fc3_time_2, self.b_time_1, self.b_time_2):
            nn.init.xavier_normal_(lay.weight)
        nn.init.zeros_(self.b_time_1.bias)
        nn.init.zeros_(self.b_time_2.bias)

    # ------------------------------------------------------------------ #
    def time_features(self, t: torch.Tensor) -> torch.Tensor:
        """Time features for a batch of times t (N,): (N, 2) or (N, 1)."""
        t = t.to(self.device).float().reshape(-1)
        if self.encoding == "periodic":
            return torch.stack(
                (torch.sin(self.omega * t), torch.cos(self.omega * t)), dim=1
            )
        if self.encoding == "autonomous":
            return torch.zeros(t.shape[0], 1, device=self.device)
        return t.unsqueeze(1)

    def encode_time(self, t) -> torch.Tensor:
        """Features of a scalar time, shape (1, t_dim)."""
        if not torch.is_tensor(t):
            t = torch.tensor(float(t))
        return self.time_features(t.reshape(1))

    def dynamics(self, t, x: torch.Tensor) -> torch.Tensor:
        """f_Theta(x, t); x has shape (batch, d)."""
        phi = self.encode_time(t)
        b1 = self.b_time_1(phi)
        b2 = self.b_time_2(phi)
        out1 = self.non_linearity(x.matmul(self.fc1_time_1.weight.t()) + b1)
        out2 = self.non_linearity(x.matmul(self.fc1_time_2.weight.t()) + b2)
        out1 = out1.matmul(self.fc3_time_1.weight.t())
        out2 = out2.matmul(self.fc3_time_2.weight.t())
        return torch.cat((out1, out2), dim=1)

    # ------------------------------------------------------------------ #
    def integrate(self, u: torch.Tensor, eval_times: torch.Tensor) -> torch.Tensor:
        """Integrate from state u along the given absolute times.

        eval_times must start at the trajectory's current time; the field is
        evaluated at absolute time (no reset), which is legitimate because
        f_Theta is exactly T_hat-periodic.
        """
        dt = self.T_hat / (self.time_steps_per_period - 1)
        out = odeint(self.dynamics, u, eval_times.to(self.device).float(),
                     method=self.method, options={"step_size": dt})
        return out

    def one_period_trajectory(self, u: torch.Tensor) -> torch.Tensor:
        """Trajectory over [0, T_hat] on the training grid; shape (N_t, batch, d)."""
        ts = torch.linspace(0.0, self.T_hat, self.time_steps_per_period)
        return self.integrate(u, ts)
