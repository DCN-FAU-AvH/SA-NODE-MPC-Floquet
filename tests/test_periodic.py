import unittest

import numpy as np
import torch

from baselines.floquet.periodic_sanode import PeriodicSANODE
from sanode.periodic import Drive, cycle, ivp, orbit_distance
from sanode.refit import divergence_proxy, pack, phase, trajectory


class TestPeriodic(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = PeriodicSANODE(
            device=torch.device("cpu"), hidden_dim=16, T_hat=6.4
        )
        self.drive = Drive(self.model.state_dict(), "periodic", 6.4)

    def test_periods(self):
        for name in ("stuart_landau", "van_der_pol"):
            rhs, t, p = cycle(name)
            y = ivp(rhs, p, t, np.linspace(0, t, 201))
            self.assertLess(float(np.linalg.norm(y[-1] - p)), 1e-10)
            self.assertLess(orbit_distance(y, y), 1e-14)
            if name == "van_der_pol":
                self.assertAlmostEqual(t, 6.3807, places=4)

    def test_variational_and_divergence(self):
        a = np.array([0.25, 0.1])
        _, matrix, log_det = self.drive.variational(a)
        h = 2e-6
        cols = []
        for shift in h * np.eye(2):
            cols.append(
                (
                    ivp(self.drive.rhs, a + shift, 6.4)[-1]
                    - ivp(self.drive.rhs, a - shift, 6.4)[-1]
                )
                / (2 * h)
            )
        np.testing.assert_allclose(matrix, np.stack(cols, 1), rtol=2e-6, atol=1e-7)
        self.assertAlmostEqual(np.linalg.det(matrix), np.exp(log_det), places=8)
        y = ivp(self.drive.rhs, a, 6.4, np.linspace(0, 6.4, 1025))
        proxy = divergence_proxy(
            pack(self.model),
            torch.tensor(y, dtype=torch.float32),
            phase(torch.linspace(0, 6.4, 1025), 6.4),
            6.4 / 1024,
        )
        self.assertAlmostEqual(float(np.exp(log_det)), proxy.item(), places=4)

    def test_physical_clock(self):
        a = torch.tensor([0.1, 0.2])
        y, _ = self.drive.rollout(a.numpy().astype(float), 6.38, 1, 100)
        x = trajectory(
            pack(self.model), a, phase(torch.linspace(0, 6.38, 201), 6.4), 6.38 / 100
        )
        np.testing.assert_allclose(x.detach().numpy(), y, atol=2.0e-5)
        x.square().sum().backward()
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in self.model.parameters())
        )
