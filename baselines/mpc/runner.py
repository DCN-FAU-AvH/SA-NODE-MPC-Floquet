"""Training on the original rectangular grid with optional global baselines."""

import random
from dataclasses import replace

import numpy as np
import torch

from .baselines import MonolithicNeuralODE, MonolithicSANODE
from .datasets_long import PRESETS, simulate
from .mpc_trainer import MPCTrainer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_grid(out, preset, c):
    """Stop scoring at the covered endpoint when the window budget binds."""
    set_seed(c["seed"])
    grid = replace(PRESETS[preset], grid_step=c["grid_step"], N_t=c["N_t"])
    t, u, _ = simulate(grid)
    cpu = torch.device("cpu")
    trainer = MPCTrainer(
        device=cpu,
        data_t=t,
        data_u=u,
        eps=c["eps"],
        hidden_dim=c["hidden_dim"],
        eps_criterion="max",
        non_linearity="relu",
        lr=c["lr"],
        lr_step_size=c["lr_step_size"],
        lr_gamma=c["lr_gamma"],
        reg="barron",
        lambda_reg=c["lambda_reg"],
        fit_weight=c["fit_weight"],
        warm_start=True,
        reset_optimizer=True,
        max_epochs_per_window=c["epochs_per_window"],
        min_window_steps=c["min_window_steps"],
        max_segments=c["max_segments"],
        train_horizon_cap=c.get("train_horizon_cap"),
        seed=c["seed"],
        log_every=c["log_every"],
        save_dir=str(out / "checkpoints"),
    )
    model = trainer.train().model
    switches = model.switch_times.detach().numpy()
    stop = int(torch.argmin(torch.abs(t - switches[-1]))) + 1
    with torch.no_grad():
        pred = model.trajectory_left_limit(t[:stop], u[:stop])
        peak = float(torch.linalg.vector_norm(pred - u[:stop], dim=-1).max())
    np.savez_compressed(
        out / "trajectories.npz",
        switch_times=switches,
        t=t[:stop].numpy(),
        u_true=u[:stop].numpy(),
        u_pred=pred.numpy(),
    )
    result = dict(
        n_windows=model.num_windows(),
        covered=float(switches[-1]),
        complete=stop == len(t),
        grid_peak=peak,
    )
    if c.get("run_baselines"):
        if not result["complete"]:
            raise ValueError(
                "A full trajectory is required for the matched-budget baselines."
            )
        for label, network, offset, penalty in [
            ("monolithic_sa", MonolithicSANODE, 997, c["lambda_reg"]),
            ("monolithic_node", MonolithicNeuralODE, 1997, 0.0),
        ]:
            # Preserve the initialization and seed order of the single-field fits.
            baseline = network(
                device=cpu,
                data_dim=u.shape[2],
                hidden_dim=c["hidden_dim"],
                T=float(t[-1]),
                time_steps=len(t),
            )
            set_seed(c["seed"] + offset)
            baseline.train(
                data_t=t,
                data_u=u,
                epochs=model.num_windows() * c["epochs_per_window"],
                lr=c["lr"],
                lr_step_size=c["lr_step_size"],
                lr_gamma=c["lr_gamma"],
                lambda_reg=penalty,
                fit_weight=c["fit_weight"],
                log_every=c["log_every"],
            )
            with torch.no_grad():
                y = baseline.trajectory(u[0], t, include_initial=True)
                result[label] = float(torch.linalg.vector_norm(y - u, dim=-1).max())
    return result
