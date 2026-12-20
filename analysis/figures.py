"""Figures from per-seed arrays. No fitted trend extrapolates past the data."""

from __future__ import annotations

from matplotlib import pyplot as plt

BLUE = "#14659a"
RED = "#b64627"
GREEN = "#13785d"
INK = "#1f3143"
GRAY = "#687480"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "mathtext.fontset": "stix",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.75,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlepad": 9,
            "axes.edgecolor": GRAY,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.grid": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.axisbelow": True,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 200,
        }
    )


def export(fig, folder, stem):
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        folder / f"{stem}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(folder / f"{stem}.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


def pick(rows, **filters):
    return [r for r in rows if all(r.get(k) == v for k, v in filters.items())]
