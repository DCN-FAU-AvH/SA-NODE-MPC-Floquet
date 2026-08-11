"""Figure: window count versus tolerance (pendulum, T = 10).

Single panel.  The two cap-saturated runs are marked; their composite
error is annotated inside the axes, below the points, so no text
touches the frame.
"""

from __future__ import annotations

import numpy as np

from _data import results_json

import figstyle as fs


def main() -> None:
    p3 = results_json("P3_eps_sweep")

    eps = np.array([r["eps"] for r in p3["rows"]], dtype=float)
    Ne = np.array([r["N"] for r in p3["rows"]], dtype=float)
    cap = p3.get("max_segments")

    fig, ax = fs.single_row3()
    ax.plot(eps, Ne, "s-", color=fs.VERMILLION, ms=9,
            label=r"adaptive $N(\varepsilon)$")
    if cap:
        fs.ref_hline(ax, cap, label=rf"window cap $S={cap}$")
    # Cap-bound runs are flagged by the count reaching S.  The old annotation
    # quoted a 22.9 "error" there, which was the truth against a zero-filled
    # uncovered tail -- not a prediction error; on the uncovered stretch the
    # composite is undefined, so no error is quoted.
    capped = Ne >= (cap or np.inf)
    if capped.any():
        ax.plot(eps[capped], Ne[capped], "s", ms=9,
                markerfacecolor="none", markeredgecolor=fs.BLACK,
                markeredgewidth=1.6,
                label="cap binds: horizon uncovered")
    ax.invert_xaxis()
    ax.set_xlabel(r"tolerance $\varepsilon$")
    ax.set_ylabel(r"window count $N$")
    ax.set_ylim(3, float(cap) + 3.5 if cap else None)
    fs.legend_below(ax, ncol=1, fontsize=11)

    fs.save(fig, "fig_NvsEps")
    print("fig_NvsEps.pdf written")


if __name__ == "__main__":
    main()
