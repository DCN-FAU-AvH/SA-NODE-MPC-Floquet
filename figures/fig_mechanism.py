"""Schematic figures: the Poincare reset mechanism, one panel per file.

  fig_mech_contract.pdf  certified transverse contraction: a trajectory
                         spirals onto the orbit; section crossings
                         converge geometrically
  fig_mech_drift.pdf     the one non-resettable error: phase drift
Data-free schematics; drawn with the shared style module.
"""

from __future__ import annotations

import numpy as np

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import figstyle as fs


def contraction() -> None:
    fig, ax = fs.single()
    th = np.linspace(0, 2 * np.pi, 400)
    fs.limit_cycle(ax, np.cos(th), np.sin(th), label=r"$\Gamma$")
    s = np.linspace(0, 6 * np.pi, 900)
    r = 1 + 0.55 * np.exp(-0.28 * s)
    ax.plot(r * np.cos(s), r * np.sin(s), color=fs.VERMILLION, lw=1.1,
            label=r"learned flow $\Phi_\Theta$")
    ax.plot([1.0 - 0.45, 1.0 + 0.62], [0, 0], color=fs.BLACK, lw=1.0)
    ax.annotate(r"$\Sigma$", (1.53, 0.05), fontsize=9)
    for k in range(4):
        rk = 1 + 0.55 * np.exp(-0.28 * 2 * np.pi * k)
        ax.plot([rk], [0], "o", ms=5, color=fs.BLUE, zorder=5)
    ax.plot([1], [0], "o", ms=5, mfc="none", mec=fs.BLACK, zorder=5)
    ax.annotate(r"$P_\Theta^k y \to x_\Theta^*$", (0.62, -0.30),
                fontsize=8.5, color=fs.BLUE)
    ax.annotate(r"$\rho_\Theta<1$", (-0.55, 0.32), fontsize=9.5,
                color=fs.VERMILLION)
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.55, 1.55)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper left", fontsize=6.8)
    fs.save(fig, "fig_mech_contract")
    print("fig_mech_contract.pdf written")


def drift() -> None:
    fig, ax = fs.single()
    th = np.linspace(0, 2 * np.pi, 400)
    fs.limit_cycle(ax, np.cos(th), np.sin(th))
    phi_true = 0.9
    d = 0.55
    ax.plot([np.cos(phi_true)], [np.sin(phi_true)], "o", ms=7,
            color=fs.NAVY, zorder=5)
    ax.annotate(r"$\Phi_f(k\hat T;x_0)$",
                (np.cos(phi_true) + 0.1, np.sin(phi_true) + 0.10),
                fontsize=8.5, color=fs.NAVY)
    ax.plot([np.cos(phi_true + d)], [np.sin(phi_true + d)], "o",
            ms=7, color=fs.VERMILLION, zorder=5)
    ax.annotate(r"$\Phi_\Theta(k\hat T;x_0)$",
                (np.cos(phi_true + d) - 1.45, np.sin(phi_true + d) + 0.12),
                fontsize=8.5, color=fs.VERMILLION)
    arc = np.linspace(phi_true, phi_true + d, 60)
    ax.plot(1.14 * np.cos(arc), 1.14 * np.sin(arc), color=fs.BLACK, lw=1.0)
    mid = phi_true + d / 2
    ax.annotate(r"drift $\sim k\,|T_\Theta-\hat T|$",
                (1.3 * np.cos(mid) - 0.75, 1.3 * np.sin(mid) + 0.06),
                fontsize=8.5)
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.55, 1.55)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    fs.save(fig, "fig_mech_drift")
    print("fig_mech_drift.pdf written")


def main() -> None:
    contraction()
    drift()


if __name__ == "__main__":
    main()
