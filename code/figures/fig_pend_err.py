"""Figure: pendulum, sup-over-IC error on a logarithmic scale.

Single panel.  The monolithic errors grow exponentially along the
horizon (dashed guide line: least-squares fit of the NODE baseline);
the composite error is reset at each switch time and stays at the
tolerance.  The y-range is clipped so the growth, not the numerical
floor, fills the panel.
"""

from __future__ import annotations

import numpy as np

from _data import npz, read_csv

import figstyle as fs


def main() -> None:
    err = read_csv("P1_pendulum", "err_series.csv")
    err5 = read_csv("P5_predicted_ic", "err_series.csv")
    data = npz("P1_pendulum", "trajectories.npz")
    switches = data["switch_times"]

    t = np.array([float(r["t"]) for r in err])
    e_mpc = np.array([float(r["mpc_err"]) for r in err])
    e_sa = np.array([float(r["mono_sa_err"]) for r in err])
    e_no = np.array([float(r["mono_node_err"]) for r in err])
    e_pred = np.array([float(r["pred_ic_err"]) for r in err5])

    # exponential guide: LS fit of log(err_NODE) on the growth phase
    m = (t > 0.2) & (t < 6.0) & (e_no > 1e-8)
    slope, icept = np.polyfit(t[m], np.log(e_no[m]), 1)

    fig, ax = fs.single_row3()
    ax.semilogy(t, np.maximum(e_sa, 1e-9), color=fs.AMBER,
                label="monolithic SA-NODE")
    ax.semilogy(t, np.maximum(e_no, 1e-9), color=fs.PURPLE,
                label="monolithic NODE")
    ax.semilogy(t, np.maximum(e_pred, 1e-9), color=fs.VERMILLION, ls="-.",
                label="composite, predicted-IC")
    ax.semilogy(t, np.maximum(e_mpc, 1e-9), color=fs.BLUE,
                label="composite, data-IC")
    t_end = min(7.5, (np.log(5.0) - icept) / slope)   # keep the guide inside
    tt = np.linspace(0.0, t_end, 40)
    ax.semilogy(tt, np.exp(icept + slope * tt), color=fs.BLACK, ls="--",
                lw=1.0, label=rf"$\propto e^{{{slope:.2f}\,t}}$")
    fs.eps_line(ax, 0.5, label=r"$\varepsilon$")
    for s in switches[1:-1]:
        fs.switch_line(ax, s)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\sup_{\mathbf{x}_0}\|e(t)\|$")
    ax.set_ylim(5e-2, 6.0)
    # Legend labels are kept short and the font one step down: with
    # bbox_inches='tight' a wide legend inflates the saved width, and the
    # panel is then scaled down relative to its two neighbours in Fig. 5.2.
    fs.legend_below(ax, ncol=2, fontsize=9)

    fs.save(fig, "fig_pend_err")
    print(f"fig_pend_err.pdf written (fitted rate e^{{{slope:.2f} t}})")


if __name__ == "__main__":
    main()
