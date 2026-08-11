"""End-to-end experiment runner for MPC-SA-NODE vs monolithic baselines.

Every demo under ``experiments/`` calls :func:`run_experiment`, which
  (i)  materialises data via a preset in ``datasets_long``;
  (ii) trains MPC-SA-NODE, MonolithicSANODE, MonolithicNeuralODE under a
       matched total-compute budget of ``N × max_epochs_per_window``;
  (iii) writes per-window CSV + manifest, two matplotlib panels, and the
        per-window checkpoints for later reuse by the paper.

The matched-budget accounting keeps the headline comparison fair: if the
MPC trainer produces ``N`` windows, each baseline is trained for
``N × max_epochs_per_window`` epochs — the same gradient-step count.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .baselines import MonolithicNeuralODE, MonolithicSANODE
from .datasets_long import LongHorizonConfig, load_preset
from .error_monitor import pointwise_error, reduce_error_series
from .mpc_sanode import MPCSANODE
from .mpc_trainer import MPCTrainer, MPCTrainingResult
from .utils_mpc import (
    dataclass_rows,
    ensure_dir,
    pick_device,
    set_master_seed,
    write_csv,
    write_manifest,
)


@dataclass
class ExperimentOutputs:
    name: str
    dir: Path
    mpc_result: MPCTrainingResult
    mpc_err_Linfty: float
    mpc_err_T: float
    mono_sa_err_Linfty: Optional[float]
    mono_sa_err_T: Optional[float]
    mono_node_err_Linfty: Optional[float]
    mono_node_err_T: Optional[float]
    total_wall_time_sec: float


def _as_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _linf_and_final(
    data_u: torch.Tensor, pred_u: torch.Tensor
) -> Tuple[float, float, np.ndarray]:
    err_full = pointwise_error(data_u, pred_u, dims=(0, 1))
    err_red = reduce_error_series(err_full, criterion="max")
    return float(err_red.max()), float(err_red[-1]), err_red


def run_experiment(
    *,
    preset: str,
    eps: float,
    out_dir: Path | str,
    hidden_dim: int = 1000,
    max_epochs_per_window: int = 10_000,
    lr: float = 1e-3,
    lr_step_size: int = 1000,
    lr_gamma: float = 0.8,
    reg: str = "barron",
    lambda_reg: float = 1e-4,
    lambda_cont: float = 0.0,
    fit_weight: float = 100.0,
    warm_start: bool = True,
    min_window_steps: int = 5,
    max_segments: int = 20,
    train_horizon_cap: Optional[float] = None,
    seed: int = 42,
    run_baselines: bool = True,
    data_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    preset_config: Optional[LongHorizonConfig] = None,
    log_every: int = 1000,
    device: Optional[torch.device | str] = None,
    grid_step: Optional[float] = None,
    N_t_override: Optional[int] = None,
) -> ExperimentOutputs:
    """Run one MPC experiment + optional monolithic baselines.

    Returns an :class:`ExperimentOutputs` record and writes artefacts under
    ``out_dir``: per-window checkpoints, manifest.json, per_window.csv,
    mpc_panel.pdf, baselines_err.pdf.
    """
    out_dir = ensure_dir(out_dir)
    if device is None:
        device = pick_device(prefer_cuda=True)
    elif isinstance(device, str):
        device = torch.device(device)
    set_master_seed(seed)

    if data_override is not None:
        data_t, data_u = data_override
    elif grid_step is not None or N_t_override is not None:
        from .datasets_long import PRESETS, simulate
        base = PRESETS[preset]
        from dataclasses import replace
        cfg = replace(
            base,
            grid_step=grid_step if grid_step is not None else base.grid_step,
            N_t=N_t_override if N_t_override is not None else base.N_t,
        )
        data_t, data_u, _ = simulate(cfg)
    else:
        data_t, data_u, _ = load_preset(preset)
    data_t = data_t.to(device)
    data_u = data_u.to(device)
    T_total = float(data_t[-1].item())

    t_start = time.time()

    mpc_trainer = MPCTrainer(
        device=device,
        data_t=data_t,
        data_u=data_u,
        hidden_dim=hidden_dim,
        eps=eps,
        eps_criterion="max",
        non_linearity="relu",
        adjoint=False,
        lr=lr,
        lr_step_size=lr_step_size,
        lr_gamma=lr_gamma,
        reg=reg,
        lambda_reg=lambda_reg,
        lambda_cont=lambda_cont,
        fit_weight=fit_weight,
        warm_start=warm_start,
        reset_optimizer=True,
        max_epochs_per_window=max_epochs_per_window,
        min_window_steps=min_window_steps,
        max_segments=max_segments,
        train_horizon_cap=train_horizon_cap,
        seed=seed,
        log_every=log_every,
        save_dir=str(out_dir / "checkpoints"),
    )
    mpc_result = mpc_trainer.train()
    mpc_model: MPCSANODE = mpc_result.model

    with torch.no_grad():
        # left-limit convention: the sup over [0,T] is attained just before
        # each switch, where the reset would otherwise erase it.
        mpc_pred = mpc_model.trajectory_left_limit(data_t, data_u)
    mpc_err_Linf, mpc_err_T, mpc_err_series = _linf_and_final(data_u, mpc_pred)

    # baselines under matched budget
    mono_sa_err_Linf = mono_sa_err_T = None
    mono_node_err_Linf = mono_node_err_T = None
    mono_sa_err_series: Optional[np.ndarray] = None
    mono_node_err_series: Optional[np.ndarray] = None
    if run_baselines:
        N_windows = mpc_model.num_windows()
        mono_epochs = N_windows * max_epochs_per_window

        mono_sa = MonolithicSANODE(
            device=device,
            data_dim=data_u.shape[2],
            hidden_dim=hidden_dim,
            T=T_total,
            time_steps=int(data_t.shape[0]),
        )
        set_master_seed(seed + 997)
        mono_sa.train(
            data_t=data_t,
            data_u=data_u,
            epochs=mono_epochs,
            lr=lr,
            lr_step_size=lr_step_size,
            lr_gamma=lr_gamma,
            lambda_reg=lambda_reg,
            fit_weight=fit_weight,
            log_every=log_every,
        )
        with torch.no_grad():
            mono_sa_pred = mono_sa.trajectory(data_u[0], data_t, include_initial=True)
        mono_sa_err_Linf, mono_sa_err_T, mono_sa_err_series = _linf_and_final(
            data_u, mono_sa_pred
        )

        mono_node = MonolithicNeuralODE(
            device=device,
            data_dim=data_u.shape[2],
            hidden_dim=hidden_dim,
            T=T_total,
            time_steps=int(data_t.shape[0]),
        )
        set_master_seed(seed + 1997)
        mono_node.train(
            data_t=data_t,
            data_u=data_u,
            epochs=mono_epochs,
            lr=lr,
            lr_step_size=lr_step_size,
            lr_gamma=lr_gamma,
            lambda_reg=0.0,
            fit_weight=fit_weight,
            log_every=log_every,
        )
        with torch.no_grad():
            mono_node_pred = mono_node.trajectory(
                data_u[0], data_t, include_initial=True
            )
        mono_node_err_Linf, mono_node_err_T, mono_node_err_series = _linf_and_final(
            data_u, mono_node_pred
        )

    total_time = time.time() - t_start

    # -------------------------------------------------------------------- #
    #  Artefacts                                                           #
    # -------------------------------------------------------------------- #
    write_csv(
        dataclass_rows(mpc_result.per_window),
        out_dir / "per_window.csv",
    )

    manifest: Dict[str, object] = {
        "preset": preset,
        "eps": eps,
        "seed": seed,
        "T_total": T_total,
        "hidden_dim": hidden_dim,
        "max_epochs_per_window": max_epochs_per_window,
        "warm_start": warm_start,
        "train_horizon_cap": train_horizon_cap,
        "lambda_reg": lambda_reg,
        "lambda_cont": lambda_cont,
        "reg": reg,
        "num_windows": mpc_model.num_windows(),
        "switch_times": [float(t) for t in mpc_model.switch_times.detach().cpu()],
        "per_window_params": mpc_model.per_window_parameters(),
        "mpc_total_params": mpc_model.total_parameters(),
        "mpc_err_Linfty": mpc_err_Linf,
        "mpc_err_T": mpc_err_T,
        "monolithic_sa_err_Linfty": mono_sa_err_Linf,
        "monolithic_sa_err_T": mono_sa_err_T,
        "monolithic_node_err_Linfty": mono_node_err_Linf,
        "monolithic_node_err_T": mono_node_err_T,
        "total_wall_time_sec": total_time,
    }
    write_manifest(manifest, out_dir / "manifest.json")

    # Raw series for downstream figure scripts (figures/ read these; the
    # runner itself never plots).
    t_np = _as_numpy(data_t)
    u_np = _as_numpy(data_u)
    pred_np = _as_numpy(mpc_pred)

    err_rows = []
    for i in range(len(t_np)):
        row = {"t": float(t_np[i]), "mpc_err": float(mpc_err_series[i])}
        if mono_sa_err_series is not None:
            row["mono_sa_err"] = float(mono_sa_err_series[i])
        if mono_node_err_series is not None:
            row["mono_node_err"] = float(mono_node_err_series[i])
        err_rows.append(row)
    write_csv(err_rows, out_dir / "err_series.csv")

    np.savez_compressed(
        out_dir / "trajectories.npz",
        t=t_np,
        u_true=u_np,
        u_pred=pred_np,
        switch_times=np.asarray(
            [float(t) for t in mpc_model.switch_times.detach().cpu()]
        ),
    )

    return ExperimentOutputs(
        name=preset,
        dir=Path(out_dir),
        mpc_result=mpc_result,
        mpc_err_Linfty=mpc_err_Linf,
        mpc_err_T=mpc_err_T,
        mono_sa_err_Linfty=mono_sa_err_Linf,
        mono_sa_err_T=mono_sa_err_T,
        mono_node_err_Linfty=mono_node_err_Linf,
        mono_node_err_T=mono_node_err_T,
        total_wall_time_sec=total_time,
    )
