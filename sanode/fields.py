"""Single-layer vector fields with component-specific or shared hidden features."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SAField(nn.Module):
    """d ReLU branches of width p with affine time bias. Parameter count p d(d+3)."""

    def __init__(self, d, p):
        super().__init__()
        # Match the order of the original two-branch random initialisation.
        space = [nn.Linear(d, p, bias=False) for _ in range(d)]
        time = [nn.Linear(1, p) for _ in range(d)]
        output = [nn.Linear(p, 1, bias=False) for _ in range(d)]
        for layer in space + output + time:
            nn.init.xavier_normal_(layer.weight)
        self.space = nn.Parameter(torch.stack([layer.weight for layer in space]))
        self.time = nn.Parameter(torch.stack([layer.weight[:, 0] for layer in time]))
        self.bias = nn.Parameter(torch.zeros(d, p))
        self.output = nn.Parameter(torch.stack([layer.weight[0] for layer in output]))

    def forward(self, x, s):
        b = self.bias + s * self.time
        a = F.linear(x, self.space.flatten(0, 1), b.flatten())
        return (a.relu().view(x.shape[0], *b.shape) * self.output).sum(-1)

    def barron(self):
        return (self.space.norm(dim=(0, 2)) * self.output.norm(dim=0)).sum()

    @classmethod
    def from_checkpoint(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]

        def pair(key):
            return torch.stack([d[key.format(i)] for i in [1, 2]])

        model = cls(2, d["fc1_time_1.weight"].shape[0])
        model.load_state_dict(
            dict(
                space=pair("fc1_time_{}.weight"),
                time=pair("b_time_{}.weight")[:, :, 0],
                bias=pair("b_time_{}.bias"),
                output=pair("fc3_time_{}.weight")[:, 0],
            )
        )
        return model


class SharedField(nn.Module):
    """Dense ReLU NODE with shared hidden units and an optional scalar time input."""

    def __init__(self, d, h, timed):
        super().__init__()
        self.timed = timed
        self.hidden = nn.Linear(d + int(timed), h)
        self.readout = nn.Linear(h, d)
        for layer in [self.hidden, self.readout]:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, s):
        if self.timed:
            x = torch.cat((x, x.new_full((len(x), 1), s)), 1)
        return self.readout(self.hidden(x).relu())


def field(name, d, p, seed):
    torch.manual_seed(seed)  # Must precede module construction.
    if name == "sa":
        return SAField(d, p)
    if name == "time":
        h = round((p * d * (d + 3) - d) / (2 * d + 2))
        return SharedField(d, h, True)
    if name == "auto":
        return SharedField(d, p, False)
    raise ValueError(name)


def n_parameters(module):
    return sum(t.numel() for t in module.parameters())


def euler(net, x, start, dt, steps, substeps=1):
    """Samples after each step. The caller supplies the proper clock origin."""
    h = dt / substeps
    path = []
    for j in range(steps):
        for k in range(substeps):
            x = x + h * net(x, start + (j * substeps + k) * h)
        path.append(x)
    return torch.stack(path)
