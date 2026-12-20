"""Pure integration, sampling and checkpoint utilities for the second study."""

from __future__ import annotations

import hashlib

import numpy as np
import torch


def trajectory(net, x, dt, steps, solver, substeps=1, start=0.0):
    """Return post-step samples. The clock origin is external to this routine."""
    h = dt / substeps
    path = []
    for j in range(steps):
        for k in range(substeps):
            t = start + (substeps * j + k) * h
            f = net(x, t)
            if solver == "euler":
                x = x + h * f
            elif solver == "rk4":
                b = net(x + (0.5 * h) * f, t + 0.5 * h)
                c = net(x + (0.5 * h) * b, t + 0.5 * h)
                d = net(x + h * c, t + h)
                x = x + (h / 6) * (f + 2 * b + 2 * c + d)
            else:
                raise ValueError(solver)
        path.append(x)
    return torch.stack(path)


def batches(n, batch, seed):
    if not 1 <= batch <= n:
        raise ValueError((n, batch))
    if n == batch:
        while True:
            yield slice(None)
    # A separate stream per window, shared across architectures. No short batch.
    gen = torch.Generator().manual_seed(seed)
    while True:
        ids = torch.randperm(n, generator=gen)
        for i in range(0, n - batch + 1, batch):
            yield ids[i : i + batch]


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def save_model(path, model):
    np.savez_compressed(
        path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    )


def restore(path, model):
    with np.load(path, allow_pickle=False) as ar:
        model.load_state_dict({k: torch.from_numpy(ar[k]) for k in ar.files})
    return model


def grad_norm(net):
    return float(
        torch.linalg.vector_norm(
            torch.stack(
                [p.grad.detach().norm() for p in net.parameters() if p.grad is not None]
            )
        )
    )


@torch.no_grad()
def measure(net, data, dt, solver, substeps=1, chunk=128):
    """RMS and maximum of Euclidean state errors. No supplied IC in the mean."""
    squares = []
    for y in data.split(chunk, dim=1):
        err = trajectory(net, y[0], dt, len(y) - 1, solver, substeps) - y[1:]
        squares.append(err.double().square().sum(-1))
    e2 = torch.cat(squares, dim=1)
    if not torch.isfinite(e2).all():
        raise FloatingPointError("Invalid training/validation trajectory")
    return float(e2.mean().sqrt()), float(e2.max().sqrt())
