"""Single source of figure style for the SA-NODE long-horizon paper.

Rules enforced project-wide (checked by checks/check_no_grey.py and
checks/check_aspect.py):

  * every axes box has the SAME geometry: AX_W x AX_H inches (uniform aspect
    ratio across all figures, single- or multi-panel);
  * no grey lines anywhere: no grids, no grey reference lines, no grey data
    curves.  Reference elements use the named palette colors below;
  * figure scripts never call ``plt.subplots`` directly, never call
    ``ax.grid``, and never pass literal grey colors; they use
    :func:`panels` and the semantic helpers.

Palette: Okabe-Ito (colorblind safe) plus a dark navy for reference/true
curves.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
#  Geometry: one axes box for the whole paper                                 #
# --------------------------------------------------------------------------- #
AX_W = 3.3   # inches, width of one axes box
AX_H = 2.5   # inches, height of one axes box (4:3-ish, uniform everywhere)

# --------------------------------------------------------------------------- #
#  Palette (no grey)                                                          #
# --------------------------------------------------------------------------- #
BLUE = "#0072B2"        # MPC / primary method
VERMILLION = "#D55E00"  # Floquet / secondary method, eps threshold
GREEN = "#009E73"       # limit cycle / reference orbit
AMBER = "#E69F00"       # third series (monolithic SA-NODE)
PURPLE = "#CC79A7"      # fourth series (monolithic NODE)
NAVY = "#1A2B4C"        # true trajectory / ground truth
BLACK = "#000000"       # envelopes / fits

RC = {
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "mathtext.fontset": "cm",
}


def panels(ncols: int, nrows: int = 1, **kwargs):
    """Return (fig, axes) with every axes box AX_W x AX_H inches.

    The ONLY approved way to create figures in this project.
    """
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(AX_W * ncols + 0.55 * (ncols - 1) + 0.7, AX_H * nrows + 0.5),
        **kwargs,
    )
    return fig, axes


def single(**kwargs):
    """One axes box in its own figure: the paper's standard figure unit.

    Every published figure is a single panel so captions, numbering, and
    legends never collide across panels.
    """
    return panels(1, **kwargs)


# Enlarged fonts/linework for panels placed three across (0.32\textwidth):
# the PDF is scaled by ~0.5 in the paper, so sizes here are ~2x the
# standard RC and print at the usual size.
ROW3_RC = {
    "font.size": 14,
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 1.2,
    "lines.linewidth": 2.0,
}


def single_row3(**kwargs):
    """One axes box for three-across subfigure rows (enlarged fonts)."""
    plt.rcParams.update(RC)
    plt.rcParams.update(ROW3_RC)
    fig, axes = plt.subplots(
        1, 1, figsize=(AX_W + 0.7, AX_H + 0.5), **kwargs,
    )
    return fig, axes


# --------------------------------------------------------------------------- #
#  Semantic helpers (replace all former grey idioms)                          #
# --------------------------------------------------------------------------- #
def switch_line(ax, t: float) -> None:
    """Window switch time marker (was grey dashed)."""
    ax.axvline(t, color=BLUE, lw=0.6, ls=":", alpha=0.8, zorder=1)


def eps_line(ax, eps: float, label=None) -> None:
    """Error-tolerance threshold marker (was grey dashed)."""
    ax.axhline(eps, color=VERMILLION, lw=0.9, ls="--", zorder=2, label=label)


def ref_hline(ax, y: float, label=None) -> None:
    """Generic horizontal reference (e.g. rho* or rho=1), colored not grey."""
    ax.axhline(y, color=BLACK, lw=0.9, ls=":", zorder=2, label=label)


def limit_cycle(ax, x, y, label=None) -> None:
    """True limit cycle Gamma (was grey '#bdc3c7'/'#888888')."""
    ax.plot(x, y, color=GREEN, lw=1.2, ls="--", zorder=1, label=label)


def legend_below(ax, ncol: int = 2, **kw):
    """Legend centered below the axes box.

    Keeps every axes box free of legend overlap; combined with
    bbox_inches='tight' in :func:`save`, the extra height is absorbed
    into the figure margin.
    """
    kw.setdefault("fontsize", 7)
    return ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                     ncol=ncol, frameon=False, borderaxespad=0.0,
                     handlelength=1.6, columnspacing=1.0, **kw)


def save(fig, name: str, out_dir=None) -> Path:
    """Save as PDF into paper/figs (default) and close."""
    if out_dir is None:
        code_root = Path(__file__).resolve().parent
        paper = code_root.parent / "paper"
        out_dir = paper / "figs" if paper.is_dir() else code_root / "figs"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path
