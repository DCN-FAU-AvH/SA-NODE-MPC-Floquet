"""neural_odes.py — Plain Neural ODE baseline (no SA / time-encoding structure).

This is a self-contained replacement for the NeuralODE class originally
defined in the reference implementation of [LLLZ24].

Architecture:
    f_theta(x, t) = W2 * sigma(W1 * x + b)   [time-independent MLP]

The interface is intentionally identical to SANODE so that MonolithicNeuralODE
in baselines.py can call .integrate() and .trajectory() without changes.
"""

import torch
import torch.nn as nn
from torchdiffeq import odeint, odeint_adjoint

from . import activation


class NeuralODE(nn.Module):
    """Plain (time-independent) Neural ODE for use as a baseline.

    Parameters match SANODE.__init__ for drop-in compatibility.
    """

    def __init__(
        self,
        device: torch.device,
        data_dim: int,
        hidden_dim: int,
        output_dim: int = 2,
        non_linearity: str = "relu",
        adjoint: bool = False,
        T: float = 10.0,
        time_steps: int = 10,
        method: str = "euler",
    ) -> None:
        super().__init__()
        self.device = device
        self.data_dim = data_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.adjoint = adjoint
        self.T = T
        self.time_steps = time_steps
        self.method = method
        self.non_linearity = activation(non_linearity)

        # Single hidden-layer MLP, time-independent
        self.fc1 = nn.Linear(data_dim, hidden_dim).to(device)
        self.fc2 = nn.Linear(hidden_dim, output_dim).to(device)

        nn.init.xavier_normal_(self.fc1.weight)
        nn.init.xavier_normal_(self.fc2.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def dynamics(self, t: float, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.non_linearity(self.fc1(x)))

    def integrate(
        self,
        u: torch.Tensor,
        eval_times: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dt = self.T / (self.time_steps - 1)
        if eval_times is None:
            integration_time = torch.tensor([0.0, self.T]).float().type_as(u)
        else:
            integration_time = eval_times.float().type_as(u)

        if self.adjoint:
            out = odeint_adjoint(
                self.dynamics,
                u,
                integration_time,
                method=self.method,
                options={"step_size": dt},
            )
        else:
            out = odeint(
                self.dynamics,
                u,
                integration_time,
                method=self.method,
                options={"step_size": dt},
            )

        return out[1] if eval_times is None else out[1:]

    def trajectory(self, u: torch.Tensor, timesteps: int) -> torch.Tensor:
        eval_times = torch.linspace(0.0, self.T, timesteps)
        return self.integrate(u, eval_times=eval_times)

    def forward(self, u: torch.Tensor):
        features = self.integrate(u)
        traj = self.trajectory(u, self.time_steps)
        return features, traj
