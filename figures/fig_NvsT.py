"""Figure: window count versus horizon (pendulum), with least-squares fit."""

from __future__ import annotations

import numpy as np

from _data import results_json

import figstyle as fs


def main() -> None:
    p2 = results_json("P2_NvsT")

    Ts = np.array([r["T"] for r in p2["rows"]], dtype=float)
    Ns = np.array([r["N"] for r in p2["rows"]], dtype=float)
    slope, icept = p2["fit_slope"], p2["fit_intercept"]

    fig, ax = fs.single_row3()
    ax.plot(Ts, Ns, "o", color=fs.BLUE, ms=9, label=r"adaptive $N(T)$")
    tt = np.linspace(Ts.min(), Ts.max(), 50)
    ax.plot(tt, slope * tt + icept, color=fs.BLACK, ls="--", lw=1.0,
            label=rf"fit $N \approx {slope:.2f}\,T {icept:+.2f}$")
    ax.set_xlabel(r"horizon $T$")
    ax.set_ylabel(r"window count $N$")
    ax.set_xticks(Ts)
    fs.legend_below(ax, ncol=1, fontsize=11)

    fs.save(fig, "fig_NvsT")
    print("fig_NvsT.pdf written")


if __name__ == "__main__":
    main()
