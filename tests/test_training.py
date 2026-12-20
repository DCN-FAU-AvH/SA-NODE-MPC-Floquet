"""Checks for training selection, time coordinates, information flow and scoring."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments import period_fit, window_score
from experiments.oscillator_fit import sampling
from experiments.period_score import selection_check
from sanode.clock_field import ClockField
from sanode.double_flow import Exported, advance, predict
from sanode.fields import field
from sanode.fit_tools import (
    batches,
    fingerprint,
    measure,
    restore,
    save_model,
    trajectory,
)
from sanode.io import csv_read, settings
from sanode.monitored_fit import fit_segment, safe_prefix, saturation


class Refined(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(337)
        torch.set_num_threads(1)

    def test_batch_and_scalar_clock_agree(self):
        for kind in ("sa", "time", "auto"):
            m = ClockField(kind, 32, 1, 7.5).double()
            x = torch.randn(11, 2, dtype=torch.float64)
            t = torch.rand(11, dtype=torch.float64) * 7.5
            got = m(x, t)
            want = torch.cat([m(v[None], float(u)) for u, v in zip(t, x)])
            torch.testing.assert_close(got, want, rtol=1.0e-12, atol=1.0e-12)
            stream = trajectory(m, x, 0.1, 1, "rk4", start=t)[0]
            direct = torch.cat(
                [
                    trajectory(m, v[None], 0.1, 1, "rk4", start=float(u))[0]
                    for u, v in zip(t, x)
                ]
            )
            torch.testing.assert_close(stream, direct, rtol=1.0e-12, atol=1.0e-12)

    def test_independent_double_implementation(self):
        for d in (2, 8, 16, 32):
            for name in ("sa", "time", "auto") if d == 2 else ("sa", "time"):
                scale = 3.0 if d == 2 else 1.0
                net = (
                    ClockField(name, 8, 12, scale) if d == 2 else field(name, d, 8, 12)
                ).double()
                f = Exported({k: v.numpy() for k, v in net.state_dict().items()}, scale)
                x = torch.randn(7, d, dtype=torch.float64) * 0.1
                for method in ("euler", "rk4"):
                    y = advance(f, x.numpy(), 1.3, 0.1, 6, 2, method)
                    with torch.no_grad():
                        u = trajectory(net, x, 0.1, 6, method, 2, 1.3)
                    np.testing.assert_allclose(y, u.numpy(), rtol=1.0e-12, atol=1.0e-12)

    def test_scheduled_state_and_absolute_time(self):
        def time(t, x):
            return x * 0.0 + t

        x = np.zeros((3, 2))
        cuts = [0, 5, 10]
        observed = {5: np.ones_like(x) * 3.0}
        a = predict([time], cuts, x, observed, 0.1, absolute=True)
        b = predict([time, time], cuts, x, observed, 0.1)
        np.testing.assert_allclose(a[5], 0.125)
        np.testing.assert_array_equal(a[:6], b[:6])
        np.testing.assert_allclose(a[-1], 3.375)
        np.testing.assert_allclose(b[-1], 3.125)
        with self.assertRaises(ValueError):
            predict([time], cuts, x, {10: x}, 0.1, absolute=True)

    def test_future_observation_cannot_change_past(self):
        m = ClockField("sa", 16, 1, 2.0).double()
        f = Exported({k: v.numpy() for k, v in m.state_dict().items()}, m.scale)
        x = np.ones((5, 2))
        p = [0, 5, 9, 10]
        a = predict([f] * 3, p, x, {5: x, 9: x}, 0.1)
        b = predict([f] * 3, p, x, {5: x, 9: x * 1.0e4}, 0.1)
        np.testing.assert_array_equal(a[:10], b[:10])
        self.assertGreater(abs(a[10] - b[10]).max(), 1.0)

    def test_preceding_sample_and_initial_violation(self):
        x = torch.zeros((6, 4, 2))

        def f(a, t):
            return torch.ones_like(a)

        a = safe_prefix(f, x, 0.1, "rk4", 0.3)
        self.assertEqual((a["span"], a["crossing"]), (2, 3))
        self.assertLessEqual(a["accepted_peak"], 0.3)
        self.assertGreater(a["cross_error"], 0.3)
        self.assertEqual(safe_prefix(f, x, 0.1, "euler", 0.01)["span"], 0)
        self.assertEqual(safe_prefix(f, x, 0.1, "euler", 2.0)["span"], 5)

    def test_two_sided_noisy_peak(self):
        y = np.zeros((7, 3, 2))
        z, ic, _ = window_score.error_rows(
            y, y, [0, 3, 6], {3: np.ones((3, 2)) * 2}, 0.5
        )
        self.assertEqual(z["rms"], 0.0)
        np.testing.assert_allclose(ic["peak"], np.sqrt(8.0))
        self.assertEqual(z["pass_count"], 0)

    def test_physical_error_decomposition(self):
        rng = np.random.default_rng(42)
        y = rng.normal(size=(11, 6, 8))
        r = rng.normal(size=(11, 6, 8))
        fine = rng.normal(size=(11, 6, 32))
        s, _, _ = window_score.error_rows(y, r, [0, 4, 10], {}, 0.1, fine)
        self.assertAlmostEqual(
            s["total_rms"] ** 2,
            s["truncation_rms"] ** 2 + s["rms"] ** 2 + s["twice_cross"],
        )
        a = np.pad(y, ((0, 0), (0, 0), (0, 24)))
        self.assertAlmostEqual(
            s["total_relative"], np.linalg.norm(a - fine) / np.linalg.norm(fine)
        )

    def test_sampling_and_gradient_budget(self):
        cfg = dict(settings("osc_switch"), smoke=False)
        for name in cfg["systems"]:
            a, b = sampling(cfg, name)
            self.assertEqual(len(np.unique(np.vstack((a, b)), axis=0)), 640)
        g1 = batches(2048, 32, 77)
        torch.rand(12)
        g2 = batches(2048, 32, 77)
        x = torch.cat([next(g1) for _ in range(64)])
        y = torch.cat([next(g2) for _ in range(64)])
        self.assertTrue(torch.equal(x, y))
        self.assertEqual(len(x.unique()), 2048)
        self.assertEqual(fingerprint(x), fingerprint(y))

    def test_validation_gain(self):
        def record(values):
            return [dict(step=i + 1, r=x) for i, x in enumerate(values)]

        self.assertTrue(
            saturation(record([2.0, 1.0, 0.995, 0.999]), "r", 1, 0.02)["flat"]
        )
        self.assertFalse(
            saturation(record([2.0, 1.0, 0.98, 0.93]), "r", 1, 0.02)["flat"]
        )
        self.assertFalse(saturation(record([2.0, 1.0]), "r", 1, 0.02)["flat"])

    def test_post_update_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "local"
            cfg = dict(
                settings("burgers_fit"),
                updates=6,
                check=1,
                block=2,
                save_steps=[2, 6],
                smoke=False,
            )
            x = torch.randn(6, 15, 8) * 0.2
            y = torch.randn(6, 9, 8) * 0.2
            model = field("sa", 8, 8, 42)
            meta = fit_segment(p, model, x, y, dict(seed=42), cfg, 0)
            rows = csv_read(p / "curve.csv")
            self.assertAlmostEqual(
                measure(model, y, 0.1, "rk4")[0],
                min(float(a["valid_rms"]) for a in rows),
            )
            restore(p / "step_6.npz", model)
            self.assertAlmostEqual(measure(model, y, 0.1, "rk4")[0], meta["last_valid"])
            save_model(p / "copy.npz", model)
            with np.load(p / "copy.npz") as a, np.load(p / "step_6.npz") as b:
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])

    def test_clock_selection_uses_post_update_scores(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            cfg = dict(settings("period_fit"), smoke=True)
            period_fit.prepare(out, cfg)
            case = next(period_fit.cases(cfg))
            run = out / "000"
            run.mkdir()
            result = period_fit.run(run, case, cfg)
            self.assertEqual(result["a"]["initial"], result["b"]["initial"])
            with np.load(out / "selection.npz") as target:
                y = torch.tensor(target["y"], dtype=torch.float32)
                t = float(target["grid"][-1])
            for arm in ("A", "B"):
                final = csv_read(run / arm / "curve.csv")[-1]
                err = selection_check(run / arm / "last.npz", case, y, t)
                self.assertAlmostEqual(float(final["valid_rms"]), err["valid_rms"])

    def test_stages_match(self):
        for task in ("osc_score", "burgers_score"):
            cases = list(window_score.cases(dict(settings(task), smoke=False)))
            self.assertEqual(len(cases), 48 if task == "osc_score" else 15)
            self.assertEqual(len({(q["group"], q["index"]) for q in cases}), len(cases))


if __name__ == "__main__":
    unittest.main()
