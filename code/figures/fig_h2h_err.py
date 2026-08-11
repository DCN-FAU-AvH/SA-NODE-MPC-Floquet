"""Figure: head-to-head on van der Pol, continuous error."""

from __future__ import annotations

import numpy as np

from _data import npz, results_json

import figstyle as fs


def main() -> None:
    res = results_json("C1_head2head")
    data = npz("C1_head2head", "trajectories.npz")

    t = data["t"]
    mpc_err = data["mpc_err"]
    fl_err = data["floquet_err"]
    switches = data["switch_times"]

    fig, ax = fs.single_row3()
    ax.semilogy(t, np.maximum(mpc_err, 1e-9), color=fs.BLUE,
                label=f"MPC ({res['mpc_num_windows']} windows, data-IC)")
    ax.semilogy(t, np.maximum(fl_err, 1e-9), color=fs.VERMILLION, ls="--",
                label=rf"Floquet ($\tilde\rho_T={res['floquet_rho']:.3f}$, autonomous)")
    fs.eps_line(ax, res["eps"], label=r"$\varepsilon$")
    for s in switches[1:-1]:
        fs.switch_line(ax, s)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\|e(t)\|$")
    fs.legend_below(ax, ncol=1, fontsize=10)

    fs.save(fig, "fig_h2h_err")
    print("fig_h2h_err.pdf written")


if __name__ == "__main__":
    main()
