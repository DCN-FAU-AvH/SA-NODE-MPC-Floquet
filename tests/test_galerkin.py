import unittest

import numpy as np

from sanode.galerkin import (
    advection,
    complex_modes,
    distance,
    grid_values,
    initial,
    reals,
    solve,
)


class GalerkinTest(unittest.TestCase):
    def test_quadratic_convolution(self):
        for d in (8, 16, 32):
            a = np.random.default_rng(42).normal(size=(3, d))
            v = complex_modes(a)
            k = np.arange(1, d // 2 + 1)
            adv = advection(v, k)
            for x, y in zip(v, adv):
                modes = np.r_[x[::-1].conj(), 0.0, x]
                expected = -0.5j * k * np.convolve(modes, modes)[d + 1 : d + 1 + len(k)]
                np.testing.assert_allclose(y, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.sum(a * reals(adv), axis=-1), 0.0, atol=1e-11)

    def test_parseval_and_restricted_initials(self):
        low, high = initial(4, 8, 7), initial(4, 32, 7)
        np.testing.assert_allclose(distance(low, high), 0)
        high[:, -1] += 0.05
        u = grid_values(complex_modes(high), 128)
        v = grid_values(complex_modes(low), 128)
        np.testing.assert_allclose(
            distance(low, high), np.sqrt(np.mean((u - v) ** 2, axis=-1))
        )

    def test_damping_and_forcing(self):
        a = np.zeros((1, 8))
        a[0, -1] = 0.5
        u = solve(a, 3, 0.1, 0.005, 0.05, False)
        np.testing.assert_allclose(u[-1], a * np.exp(-0.05 * 16 * 0.3), atol=1e-12)
        u = solve(0 * a, 1, 1e-6, 1e-6, 0.05)
        np.testing.assert_allclose(u[-1, 0, 1] / 1e-6, 0.5 / np.sqrt(2.0), rtol=1e-6)
