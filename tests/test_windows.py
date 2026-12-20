import unittest

import numpy as np
import torch

from sanode.fields import euler, field, n_parameters
from sanode.odes import energy, initial_grid, reference
from sanode.windows import Chain, norm, scan, simulate, uniform_cuts


class TestWindows(unittest.TestCase):
    def test_sizes_and_gradients(self):
        for kind, count in [("sa", 1280), ("time", 1280), ("auto", 642)]:
            model = field(kind, 2, 128, 42)
            self.assertEqual(n_parameters(model), count)
            x = torch.tensor([[1.0, -1.0], [0.5, 0.4]])
            y = euler(model, x, 0.3, 0.1, 3)
            y.square().sum().backward()
            self.assertTrue(
                all(torch.isfinite(p.grad).all() for p in model.parameters())
            )
        m = field("sa", 8, 16, 1)
        self.assertEqual(n_parameters(m), 16 * 8 * 11)
        x = torch.randn(5, 8)
        f = torch.stack(
            [
                ((x @ a.T + 0.1 * b + c).relu() @ w)
                for a, b, c, w in zip(m.space, m.time, m.bias, m.output)
            ],
            1,
        )
        torch.testing.assert_close(m(x, 0.1), f)

    def test_last_coordinate_and_crossing(self):
        def net(x, t):
            return torch.zeros_like(x)

        data = torch.zeros(11, 2, 32)
        data[4:, 1, -1] = 0.5
        data[5:, 1, -1] = 0.7
        self.assertEqual(scan(net, data, 0.1, 0.5, 5)[:2], (5, 5))
        self.assertEqual(scan(net, data, 0.1, 0.5, 7)[:2], (7, 5))
        self.assertEqual(scan(net, data, 0.1, 0.8, 5)[:2], (10, None))
        self.assertAlmostEqual(float(norm(data[-1]).max()), 0.7, places=6)

    def test_local_and_global_clock(self):
        def net(x, t):
            return torch.ones_like(x) * t

        data = torch.zeros(5, 2, 2)
        global_chain = Chain([net], [0, 4], [], {})
        local_chain = Chain([net, net], [0, 2, 4], [], {})
        yg, _, _ = simulate(global_chain, data, 1, 1, mono_cuts=[0, 2, 4])
        yl, _, _ = simulate(local_chain, data, 1, 1)
        self.assertEqual(float(yl[-1, 0, 0]), 1.0)
        self.assertEqual(float(yg[-1, 0, 0]), 5.0)
        self.assertEqual(float(yl[2, 0, 0]), 1.0)
        self.assertEqual(len(uniform_cuts(100, 8)), 9)
        with self.assertRaises(ValueError):
            simulate(Chain([net], [0, 3], [], {}), data, 1, 1)

    def test_guarded_reference(self):
        grid = initial_grid(2)
        sol = reference("pendulum", grid, 600, 0.1)
        self.assertLess(np.abs(energy(sol) - energy(grid)).max(), 1e-8)
        self.assertAlmostEqual(sol[-1, 22, 0], np.pi, places=11)
