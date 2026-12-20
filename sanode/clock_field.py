"""A change of units of the scalar clock. The spatial input remains physical."""

from __future__ import annotations

import torch
from torch import nn

from .fields import SAField, field


class ClockField(nn.Module):
    """Same affine time dependence, including for a batch of local times."""

    def __init__(self, model, width, seed, scale):
        super().__init__()
        self.core = field(model, 2, width, seed)
        self.scale = float(scale)

    def forward(self, x, t):
        u = t / self.scale
        if not isinstance(u, torch.Tensor) or u.ndim == 0:
            return self.core(x, u)
        if u.shape != (len(x),):
            raise ValueError("Supply one time per state")
        model = self.core
        if isinstance(model, SAField):
            h = torch.nn.functional.linear(
                x, model.space.flatten(0, 1), model.bias.flatten()
            )
            h = h.view(len(x), *model.bias.shape) + u[:, None, None] * model.time
            return (h.relu() * model.output).sum(-1)
        if model.timed:
            x = torch.cat([x, u[:, None]], dim=-1)
        return model.readout(model.hidden(x).relu())

    def barron(self):
        return self.core.barron()
