"""MPC-SA-NODE: adaptive receding-horizon training of semi-autonomous neural ODEs.

Reference: Li, Liu, Liverani, Zuazua, "Universal approximation of dynamical
systems by semi-autonomous neural ODEs and applications" (SINUM, 2024),
Remark 2.9 on the MPC perspective.
"""

from .window_sanode import WindowSANODE
from .mpc_sanode import MPCSANODE
from .mpc_trainer import MPCTrainer
from .error_monitor import ErrorMonitor, detect_first_crossing
from .baselines import MonolithicSANODE, MonolithicNeuralODE
from .runner import run_experiment, ExperimentOutputs

__all__ = [
    "WindowSANODE",
    "MPCSANODE",
    "MPCTrainer",
    "ErrorMonitor",
    "detect_first_crossing",
    "MonolithicSANODE",
    "MonolithicNeuralODE",
    "run_experiment",
    "ExperimentOutputs",
]
