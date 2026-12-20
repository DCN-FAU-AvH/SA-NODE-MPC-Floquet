"""Dealiased Fourier--Galerkin solver for the forced viscous Burgers equation.

Coordinates (..., 2K) alternate coefficients of sqrt(2) cos(kx), sqrt(2) sin(kx).
Parseval uses dx/(2 pi), hence the Euclidean vector norm is the spatial RMS.
Only the positive complex modes are evolved. The mean is exactly zero.
"""

from __future__ import annotations

import numpy as np


def initial(n, d, seed):
    if d < 8 or d % 2:
        raise ValueError("Require at least four real mode pairs")
    a = np.zeros((n, d // 2, 2))
    a[:, :4] = (
        np.random.default_rng(seed).uniform(-0.8, 0.8, (n, 4, 2))
        / np.arange(1, 5)[None, :, None] ** 2
    )
    return a.reshape(n, d)


def complex_modes(a):
    return (a[..., ::2] - 1j * a[..., 1::2]) / np.sqrt(2.0)


def reals(v):
    return np.sqrt(2.0) * np.stack((v.real, -v.imag), axis=-1).reshape(
        *v.shape[:-1], 2 * v.shape[-1]
    )


def grid_values(v, n):
    padded = np.zeros((*v.shape[:-1], v.shape[-1] + 1), dtype=complex)
    padded[..., 1:] = v
    return np.fft.irfft(padded, n=n, norm="forward")


def advection(v, k):
    n = 4 * len(k)  # n>3K prevents any folded quadratic modes from reaching |k|<=K
    u = grid_values(v, n)
    return -0.5j * k * np.fft.rfft(u * u, norm="forward")[..., 1 : len(k) + 1]


def solve(a, steps, dt, h, nu, forced=True):
    """Fourth-order integrating factor method, at equally spaced output times."""
    m = round(dt / h)
    if m < 1 or abs(h * m - dt) > 1e-12:
        raise ValueError("Internal step must divide the output spacing")
    k = np.arange(1, a.shape[-1] // 2 + 1)
    E = np.exp(-0.5 * h * nu * k**2)
    E2 = E * E

    def nonlinear(t, v):
        b = advection(v, k)
        if forced:
            b[..., 0] -= 0.25j * np.cos(t)
            b[..., 1] += 0.125 * np.sin(np.sqrt(2) * t)
        return b

    v = complex_modes(a)
    out = np.empty((steps + 1, *a.shape))
    out[0] = a
    for j in range(steps * m):
        t = j * h
        b1 = nonlinear(t, v)
        b2 = nonlinear(t + h / 2, E * (v + 0.5 * h * b1))
        b3 = nonlinear(t + h / 2, E * v + 0.5 * h * b2)
        b4 = nonlinear(t + h, E2 * v + h * E * b3)
        v = E2 * v + (h / 6) * (E2 * b1 + 2 * E * (b2 + b3) + b4)
        if (j + 1) % m == 0:
            out[(j + 1) // m] = reals(v)
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite Galerkin solution")
    return out


def distance(lo, hi):
    """Spatial RMS in a common space after zero padding, for every time and IC."""
    d = lo.shape[-1]
    return np.sqrt(
        np.sum((lo - hi[..., :d]) ** 2, axis=-1) + np.sum(hi[..., d:] ** 2, axis=-1)
    )
