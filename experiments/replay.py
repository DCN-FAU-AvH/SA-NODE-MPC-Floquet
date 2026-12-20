"""Original pendulum and Duffing fits with left-limit error measurements."""

import numpy as np
import torch

from baselines.mpc.runner import fit_grid
from sanode.fields import SAField
from sanode.windows import Chain, simulate


def cases(c):
    for name in ("pendulum", "duffing"):
        yield dict(name=name, seed=c[name]["seed"])


def fitted_chain(root, dt):
    """Read the fields learned on the initial grid for both deployments."""
    with np.load(root / "trajectories.npz") as data:
        cuts = np.rint(data["switch_times"] / dt).astype(int).tolist()
        u = torch.from_numpy(data["u_true"])
        saved = torch.from_numpy(data["u_pred"])
    nets = [
        SAField.from_checkpoint(root / f"checkpoints/window_{i:02d}.pt").eval()
        for i in range(len(cuts) - 1)
    ]
    chain = Chain(nets, cuts, [], {})
    pred, _, _ = simulate(chain, u, dt, 1)
    mask = np.ones(len(u), bool)
    mask[cuts[1:-1]] = False
    delta = float((pred[mask] - saved[mask]).norm(dim=-1).max())
    if delta > 2e-4:
        raise ValueError(f"Reset prediction mismatch: {delta}")
    return chain, u, delta


def run(out, case, c):
    name = case["name"]
    cfg = dict(c[name])
    if c["smoke"]:
        cfg.update(epochs_per_window=2, max_segments=32, eps=1000.0)
    preset = {"pendulum": "pendulum_T10", "duffing": "duffing_T15"}[name]
    stats = fit_grid(out, preset, cfg)
    if not stats["complete"]:
        raise ValueError(
            "Initial grid not covered. The original window cap was reached."
        )
    dt = (10 if name == "pendulum" else 15) / (cfg["N_t"] - 1)
    chain, truth, delta = fitted_chain(out, dt)
    curves = {}
    for mode, stride in [("data", 1), ("predicted", 0)]:
        _, errors, _ = simulate(chain, truth, dt, stride)
        curves[f"train_{mode}_0_curve"] = errors.max(dim=1).values.numpy()
    first = chain.cuts[1]
    reset, free = curves.values()
    np.testing.assert_array_equal(reset[: first + 1], free[: first + 1])
    np.savez_compressed(out / "errors.npz", cuts=chain.cuts, **curves)
    return dict(**stats, reset_peak=reset.max(), free_peak=free.max(), replay_max=delta)
