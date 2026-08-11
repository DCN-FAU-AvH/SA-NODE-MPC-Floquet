"""Figure: head-to-head on van der Pol, stroboscopic error."""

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
    T_lc = res["T_lc"]
    K = int(round(res["T_total"] / T_lc))

    n_per = (len(t) - 1) // K
    idx = np.arange(K + 1) * n_per
    ks = np.arange(K + 1)

    fig, ax = fs.single_row3()
    ax.semilogy(ks, np.maximum(mpc_err[idx], 1e-9), "s-", ms=7,
                color=fs.BLUE, label="MPC")
    ax.semilogy(ks, np.maximum(fl_err[idx], 1e-9), "o-", ms=7,
                color=fs.VERMILLION, label="Floquet")
    # The former O(k) reference line was the envelope of a theorem that does
    # not govern the deployed encoded model; it invited exactly the misreading
    # Section 4.4 warns against, so the panel now shows the data alone.
    fs.eps_line(ax, res["eps"])
    ax.set_xlabel(r"period $k$")
    ax.set_ylabel(r"$\|e(kT_{\mathrm{LC}})\|$")
    fs.legend_below(ax, ncol=2, fontsize=10)

    fs.save(fig, "fig_h2h_strobe")
    print("fig_h2h_strobe.pdf written")


if __name__ == "__main__":
    main()
