"""Figure: head-to-head on van der Pol, phase portrait."""

from __future__ import annotations

from _data import npz

import figstyle as fs


def main() -> None:
    data = npz("C1_head2head", "trajectories.npz")
    truth = data["truth"]
    mpc = data["mpc"]
    fl = data["floquet"]
    orbit = data["orbit"]

    fig, ax = fs.single_row3()
    fs.limit_cycle(ax, orbit[:, 0], orbit[:, 1], label=r"$\Gamma$")
    ax.plot(truth[:, 0], truth[:, 1], color=fs.NAVY, lw=1.0, alpha=0.6,
            label="true")
    ax.plot(mpc[:, 0], mpc[:, 1], color=fs.BLUE, lw=1.1, alpha=0.75,
            label="MPC")
    ax.plot(fl[:, 0], fl[:, 1], color=fs.VERMILLION, lw=1.1, ls="--",
            alpha=0.75, label="Floquet")
    ax.plot(*truth[0], marker="*", ms=14, color=fs.BLACK, ls="none",
            label=r"$x_0$")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    # match the axes-box aspect of the other two panels (do not force
    # data-equal scaling, which distorts the box shape); a common
    # symmetric window keeps the portrait centered and uniformly scaled.
    ax.set_xlim(-2.7, 2.7)
    ax.set_ylim(-2.7, 2.7)
    fs.legend_below(ax, ncol=3, fontsize=10)

    fs.save(fig, "fig_h2h_phase")
    print("fig_h2h_phase.pdf written")


if __name__ == "__main__":
    main()
