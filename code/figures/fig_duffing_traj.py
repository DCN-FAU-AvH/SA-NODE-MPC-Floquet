"""Figure: forced Duffing, sample trajectories, true versus composite.

Single panel.  Six representative initial conditions from the archived
P4 run; dotted vertical lines mark the switch times.
"""

from __future__ import annotations

import numpy as np

from _data import npz

import figstyle as fs


def main() -> None:
    data = npz("P4_duffing", "trajectories.npz")
    t = data["t"]
    u_true = data["u_true"]          # (N_t, N_traj, d)
    u_pred = data["u_pred"]
    switches = data["switch_times"]

    fig, ax = fs.single()

    n_traj = u_true.shape[1]
    amp = np.abs(u_true[:, :, 0]).max(axis=0)
    order = np.argsort(amp)
    sample = order[np.linspace(0, n_traj - 1, 6).astype(int)]
    # Red for the target, blue for the composite: NAVY and BLUE were too
    # close to tell apart, and the switch markers are blue as well.
    for j, k in enumerate(sample):
        ax.plot(t, u_true[:, k, 0], color=fs.VERMILLION, lw=1.0,
                label="true" if j == 0 else None)
        ax.plot(t, u_pred[:, k, 0], color=fs.BLUE, lw=1.0, ls="--",
                label="composite" if j == 0 else None)
    for s in switches[1:-1]:
        fs.switch_line(ax, s)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$x_1(t)$")
    fs.legend_below(ax, ncol=2)

    fs.save(fig, "fig_duffing_traj")
    print("fig_duffing_traj.pdf written")


if __name__ == "__main__":
    main()
