"""Regenerate the seven tables and three numerical figures of Section 5."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from sanode.io import ROOT, csv_write

from . import burgers_fields
from .figures import BLUE, GRAY, GREEN, INK, RED, export, style
from .paper_inputs import from_runs
from .paper_tables import BIASES, comparison_table, fitted, paired_intervals, tables


def panel_labels(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(axis="both", length=3)
    ax.grid(False)


def duffing_figure(data, folder):
    fig, axs = plt.subplots(1, 2, figsize=(7.85, 3.10))
    fig.subplots_adjust(left=0.085, right=0.982, bottom=0.29, top=0.88, wspace=0.31)
    x = np.arange(151) / 10
    parts = (
        (data.switches, "(a)  Original fit, training grid", "Maximum state error"),
        (
            np.array([0, 75, 150]),
            "(b)  New fits, unseen initial states",
            "Median state error",
        ),
    )
    for ax, curves, (cuts, title, ylab) in zip(axs, data.duffing_paths(), parts):
        i = cuts[1]
        reset, free = curves
        panel_labels(ax, title, "Time, $t$", ylab)
        ax.plot(
            x[: i + 1], reset[: i + 1], color=INK, lw=1.8, label="Common prediction"
        )
        if len(cuts) > 2:
            ax.plot(x[i:], free[i:], lw=1.9, color=RED, ls=(0, (4, 1.8)), label="Free")
        for start, end in zip(cuts[1:-1], cuts[2:]):
            ax.plot(
                x[start : end + 1],
                np.r_[0, reset[start + 1 : end + 1]],
                lw=1.7,
                color=BLUE,
                label="Reset" if start == i else None,
            )
            ax.vlines(x[start], 0, reset[start], color=BLUE, linestyles=":", lw=1.3)
            ax.plot(x[start], reset[start], "o", ms=4, color=INK, zorder=4)
            ax.plot(x[start], 0, "o", ms=4, color=BLUE, clip_on=False, zorder=4)
        ax.set(
            xlim=(0, 15),
            ylim=(0, max(free.max(), reset.max()) * 1.14),
            xticks=[0, 3, 6, 9, 12, 15],
        )
        if len(cuts) == 2:
            continue
        ax.annotate(
            f"$t={x[i]:g}$",
            xy=(x[i], reset[i]),
            xytext=(-8, 14),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=9,
            arrowprops=dict(arrowstyle="-", lw=0.8, color=INK),
        )
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        fontsize=9,
        handlelength=3.0,
        bbox_to_anchor=(0.5, -0.01),
    )
    export(fig, folder, "duffing_reset")


def period_figure(data, folder):
    """Plot all pairs. The left panel is scored at true-period marks only."""
    fig, axs = plt.subplots(
        1, 2, figsize=(7.85, 3.32), gridspec_kw={"width_ratios": [1.50, 1]}
    )
    fig.subplots_adjust(left=0.078, right=0.963, bottom=0.29, top=0.88, wspace=0.34)
    a, b = axs
    panel_labels(
        a,
        "(a)  Error at true-period marks",
        r"Elapsed periods, $t/\hat T$",
        "Median state error",
    )
    panel_labels(
        b,
        "(b)  Paired spectral radii",
        r"$\rho(M)$ without penalty",
        r"$\rho(M)$ with penalty",
    )
    a.set(xlim=(0, 100), ylim=(0, 4.7), xticks=range(0, 101, 20))
    b.set_aspect("equal", adjustable="box")
    b.set(
        xlim=(0, 0.2),
        ylim=(0, 0.2),
        xticks=[0, 0.05, 0.1, 0.15, 0.2],
        yticks=[0, 0.05, 0.1, 0.15, 0.2],
    )
    b.plot([0, 0.2], [0, 0.2], lw=0.85, color=INK, ls=(0, (4, 3)), zorder=0)
    b.text(0.036, 0.16, "Equal radii", color=GRAY, fontsize=8)
    b.annotate(
        "",
        (0.11, 0.11),
        (0.089, 0.154),
        arrowprops=dict(arrowstyle="-", lw=0.75, color=GRAY),
    )
    keys = []
    radius_limit = max(0.2, 1.05 * max(row["rho"] for row in data.rows.clock))
    a_limit = 4.7
    schemes = [
        (BLUE, "o", "-", "−1%"),
        (GREEN, "s", (0, (2, 1.7)), "0%"),
        (RED, "^", (0, (6, 2)), "+1%"),
    ]
    for bias, (clr, marker, ls, label) in zip(BIASES, schemes):
        plain, reg = [
            fitted(data.rows.clock, expected=range(5), percent=bias, condition=arm)
            for arm in "AB"
        ]
        curve = data.clock_series(bias, reg)
        a_limit = max(a_limit, 1.04 * curve.max())
        a.plot(np.arange(101), curve, color=clr, ls=ls, lw=1.75)
        b.scatter(
            [v["rho"] for v in plain],
            [v["rho"] for v in reg],
            marker=marker,
            edgecolor="white",
            linewidth=0.65,
            s=35,
            color=clr,
            zorder=3,
        )
        keys.append(
            Line2D([], [], marker=marker, ls=ls, lw=1.7, ms=5, color=clr, label=label)
        )
    if a_limit > 4.7:
        a.set_ylim(0, a_limit)
    if radius_limit > 0.2:
        ticks = np.linspace(0, radius_limit, 5)
        b.set(
            xlim=(0, radius_limit), ylim=(0, radius_limit), xticks=ticks, yticks=ticks
        )
        b.plot(
            [0.2, radius_limit],
            [0.2, radius_limit],
            lw=0.85,
            color=INK,
            ls=(0, (4, 3)),
            zorder=0,
        )
    fig.legend(
        handles=keys,
        loc="lower center",
        ncol=3,
        fontsize=9,
        handlelength=3.0,
        bbox_to_anchor=(0.5, -0.006),
    )
    export(fig, folder, "vdp_period")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT / "results",
        help="parent directory of the completed runs",
    )
    parser.add_argument(
        "--out", type=Path, help="figure and table directory (default ROOT/paper)"
    )
    args = parser.parse_args()
    try:
        data = from_runs(args.root)
    except FileNotFoundError as e:
        parser.error(
            f"Missing {e.filename}. Run the requested stages first and check --root."
        )
    entries = tables(data.rows)
    entries["comparison"] = comparison_table(args.root)
    dest = args.out or args.root / "paper"
    dest.mkdir(parents=True, exist_ok=True)
    for stem, tex in entries.items():
        (dest / (stem + ".tex")).write_text(tex + "\n", encoding="utf-8")
    csv_write(dest / "paired_intervals.csv", list(paired_intervals(data.rows)))
    style()
    duffing_figure(data, dest)
    burgers_fields.spacetime(*data.burgers_fields(), dest)
    period_figure(data, dest)
    print(f"Wrote {len(entries)} tables and three figures under {dest}")


if __name__ == "__main__":
    main()
