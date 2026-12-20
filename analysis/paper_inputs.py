"""Assemble the score rows and numerical fields for the manuscript figures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import burgers_fields
from .paper_tables import BIASES, SEEDS, Study, fitted, one, study
from .records import require


@dataclass(frozen=True)
class PaperInputs:
    rows: Study
    switches: np.ndarray
    replay: np.ndarray
    duffing: np.ndarray
    reference: np.ndarray
    prediction: np.ndarray
    window_sse: np.ndarray
    period_errors: np.ndarray

    def duffing_paths(self):
        """Keep both left limits, then take medians over test starts and training seeds."""
        require(self.replay.shape == (2, 151), "Expected two original curves")
        require(self.duffing.shape == (3, 2, 151, 512), "Unexpected Duffing dimensions")
        end = self.switches[1] + 1
        np.testing.assert_array_equal(self.replay[0, :end], self.replay[1, :end])
        np.testing.assert_array_equal(self.duffing[:, 0, :76], self.duffing[:, 1, :76])
        for seed, errors in zip(SEEDS, self.duffing):
            for mode, e in zip(("data", "free"), errors):
                row = one(
                    self.rows.osc,
                    design="common",
                    model="sa",
                    name="duffing",
                    mode=mode,
                    substeps=1,
                    seed=seed,
                )
                np.testing.assert_allclose(
                    np.median(e.max(axis=0)), row["median"], rtol=1e-10
                )
        return self.replay, np.median(np.median(self.duffing, axis=3), axis=0)

    def burgers_fields(self):
        require(self.reference.shape == (101, 256), "Unexpected reference shape")
        require(self.prediction.shape == (101, 32), "Unexpected output shape")
        return burgers_fields.physical_pair(
            self.reference, self.prediction, self.window_sse
        )

    def clock_series(self, bias, rows):
        require(self.period_errors.shape == (3, 5, 20001), "Clock trace length")
        traces = self.period_errors[BIASES.index(bias)]
        for seed, (e, row) in enumerate(zip(traces, rows)):
            require(row["seed"] == seed and row["deployment_complete"], "Clock pairing")
            np.testing.assert_allclose(
                [e.max(), e[10000], e[-1]],
                [row["peak_100"], row["end_50"], row["end_100"]],
                rtol=1e-6,
            )
        return np.median(traces[:, ::200], axis=0)


def from_runs(root):
    runs = study(root)
    with np.load(runs.replay / "errors.npz") as a:
        switches = a["cuts"]
        require(
            switches[0] == 0 and switches[-1] == 150 and np.all(np.diff(switches) > 0),
            "Duffing coverage",
        )
        replay = np.stack([a[f"train_{k}_0_curve"] for k in ("data", "predicted")])
    truth = np.load(runs.duffing)
    require(truth.shape == (151, 512, 2), "Unexpected held-out Duffing array")
    errors = []
    for r in fitted(
        runs.osc, design="common", model="sa", name="duffing", mode="data", substeps=1
    ):
        with np.load(r["folder"] / "trajectories.npz") as a:
            np.testing.assert_array_equal(a["cuts"], [0, 75, 150])
            np.testing.assert_array_equal(a["data"][:76], a["free"][:76])
            errors.append(
                np.linalg.norm(np.stack([a["data"], a["free"]]) - truth, axis=-1)
            )

    reference, prediction, _, _, windows = burgers_fields.coefficients(root)
    sse = np.array([r["sse_physical"] for r in windows])
    np.testing.assert_array_equal([r["stop"] for r in windows], np.arange(20, 101, 20))

    traces = []
    for bias in BIASES:
        values = []
        for r in fitted(runs.clock, expected=range(5), percent=bias, condition="B"):
            with np.load(r["folder"] / "trace.npz") as archive:
                values.append(archive["error"])
        traces.append(values)
    return PaperInputs(
        runs,
        switches,
        replay,
        np.stack(errors),
        reference,
        prediction,
        sse,
        np.asarray(traces),
    )
