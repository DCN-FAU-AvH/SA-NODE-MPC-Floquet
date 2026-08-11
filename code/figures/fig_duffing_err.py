"""Figure: forced Duffing, sup-over-IC error, composite versus monolithic.

Single panel, linear scale: the composite stays below the tolerance on
every window; the monolithic baseline violates it from early times on.
"""

from __future__ import annotations

import numpy as np

from _data import npz, read_csv

import figstyle as fs


def main() -> None:
    err = read_csv("P4_duffing", "err_series.csv")
    data = npz("P4_duffing", "trajectories.npz")
    switches = data["switch_times"]

    t = np.array([float(r["t"]) for r in err])
    e_mpc = np.array([float(r["mpc_err"]) for r in err])
    e_sa = np.array([float(r["mono_sa_err"]) for r in err])
    fig, ax = fs.single()
    ax.plot(t, e_sa, color=fs.AMBER, label="monolithic SA-NODE")
    # NODE baseline dropped: on a bounded target it duplicates the SA-NODE
    # baseline (persistent excess, no growth); the exponential exhibit is P1.
    ax.plot(t, e_mpc, color=fs.BLUE, label="composite")
    fs.eps_line(ax, 0.5, label=r"$\varepsilon$")
    for s in switches[1:-1]:
        fs.switch_line(ax, s)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\sup_{\mathbf{x}_0}\|e(t)\|$")
    ax.set_ylim(0.0, 1.1 * e_sa.max())
    fs.legend_below(ax, ncol=2)

    fs.save(fig, "fig_duffing_err")
    print("fig_duffing_err.pdf written")


if __name__ == "__main__":
    main()
