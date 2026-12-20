"""Paired refits at a fixed physical sampling grid with a variable input clock.

Fitting always uses the same samples. Only the time features and the period
used for the auxiliary divergence integral change. Model selection is handled by the paired fitting routine.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch


def state_digest(state):
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode())
        h.update(state[key].detach().numpy().tobytes())
    return h.hexdigest()


def pack(model):
    def pair(attribute):
        return torch.stack([getattr(model, attribute.format(i)).weight for i in [1, 2]])

    a = pair("fc1_time_{}")
    u = pair("b_time_{}")
    b = torch.stack([model.b_time_1.bias, model.b_time_2.bias])
    w = pair("fc3_time_{}")[:, 0]
    return a, u, b, w


def phase(t, period):
    omega = 2 * np.pi / period
    return torch.stack([torch.sin(omega * t), torch.cos(omega * t)], dim=-1)


def clock_bias(phi, u, b):
    return (phi @ u.reshape(-1, 2).T).reshape(-1, *b.shape) + b


def trajectory(weights, x0, phi, dt):
    """Classical RK4 with time features tabulated on the half-step grid."""
    a, u, b, w = weights
    bias = clock_bias(phi, u, b).unbind()

    def f(x, j):
        return ((a @ x + bias[j]).tanh() * w).sum(1)

    x = x0
    history = [x]
    for j in range(0, len(bias) - 1, 2):
        k1 = f(x, j)
        k2 = f(x + dt * 0.5 * k1, j + 1)
        k3 = f(x + dt * 0.5 * k2, j + 1)
        k4 = f(x + dt * k3, j + 2)
        x = x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        history.append(x)
    return torch.stack(history)


@torch.no_grad()
def relax(weights, x, phi, dt):
    """Return a detached path over one model period. Log any failed relaxation."""
    first = trajectory(weights, x, phi, dt)

    def usable(path):
        return bool(torch.isfinite(path).all()) and float(path.norm(dim=-1).max()) <= 50

    if not usable(first):
        return None, True
    y = first
    for _ in range(5):
        y = trajectory(weights, y[-1], phi, dt)
        if not usable(y):
            return first, True
    return y, False


def divergence_proxy(weights, curve, phi, h):
    a, u, b, w = weights
    act = torch.einsum("ipd,nd->nip", a, curve) + clock_bias(phi, u, b)
    diagonal = torch.stack([a[0, :, 0], a[1, :, 1]])
    trace = ((1 - act.tanh().square()) * w * diagonal).sum((1, 2))
    return torch.trapezoid(trace, dx=h).clamp(-20.0, 15.0).exp()
