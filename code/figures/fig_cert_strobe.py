"""Figure: van der Pol stroboscopic error across seeds, by encoding/loss."""

from __future__ import annotations

import numpy as np

from _data import RESULTS

import figstyle as fs


def main() -> None:
    fig, ax = fs.single()

    curves = [
        ("van_der_pol_periodic_B", fs.BLUE, "-",
         "periodic, with $\\mathcal{L}_F$"),
        ("van_der_pol_linear_A", fs.AMBER, "--",
         "linear, no $\\mathcal{L}_F$"),
        ("van_der_pol_linear_B", fs.PURPLE, "-.",
         "linear, with $\\mathcal{L}_F$"),
    ]
    for key, color, ls, lab in curves:
        path = RESULTS / "F1_certification" / f"strobe_{key}.npy"
        if not path.exists():
            continue
        arr = np.minimum(np.load(path), 1e6)
        k = np.arange(arr.shape[1])
        ax.semilogy(k, np.nanmedian(arr, axis=0) + 1e-9, color=color,
                    ls=ls, label=lab + ", median")
        ax.semilogy(k, np.nanmax(arr, axis=0) + 1e-9, color=color,
                    ls=":", lw=0.8, label=lab + ", worst")
    ax.set_xlabel(r"period $k$")
    ax.set_ylabel(r"$\|e(k\hat T)\|$")
    ax.set_ylim(1e-4, 2e2)
    fs.legend_below(ax, ncol=2, fontsize=6)

    fs.save(fig, "fig_cert_strobe")
    print("fig_cert_strobe.pdf written")


if __name__ == "__main__":
    main()
