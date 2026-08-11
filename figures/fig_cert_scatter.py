"""Figure: per-seed surrogate values by system, encoding, and loss."""

from __future__ import annotations

import numpy as np

from _data import read_csv, results_json

import figstyle as fs


def main() -> None:
    rows = read_csv("F1_certification", "per_seed.csv")
    meta = results_json("F1_certification")

    fig, ax = fs.single()

    groups = [
        ("stuart_landau", "periodic", 0.0),
        ("stuart_landau", "linear", 1.0),
        ("van_der_pol", "periodic", 2.4),
        ("van_der_pol", "linear", 3.4),
    ]
    rng = np.random.default_rng(0)
    labelled = set()
    for sys_name, enc, x0 in groups:
        for cond, color, dx in [("A", fs.AMBER, -0.10), ("B", fs.BLUE, 0.10)]:
            sel = [r for r in rows
                   if r["system"] == sys_name and r["encoding"] == enc
                   and r["condition"] == cond]
            # plot the transverse spectral radius, the quantity the theory
            # needs; the determinant surrogate the loss controls is smaller
            vals = [float(r["lam_max"]) for r in sel
                    if r["lam_max"] not in ("", "None")
                    and np.isfinite(float(r["lam_max"]))]
            n_fail = len(sel) - len(vals)
            xs = x0 + dx + rng.uniform(-0.07, 0.07, size=len(vals))
            lab = ("no $\\mathcal{L}_F$" if cond == "A"
                   else "with $\\mathcal{L}_F$")
            show = lab not in labelled
            labelled.add(lab)
            ax.semilogy(xs, vals, "o", ms=3.8, color=color, alpha=0.85,
                        label=lab if show else None)
            if n_fail:
                ax.annotate(f"${n_fail}\\times$ deg.", (x0 + dx, 2.2),
                            ha="center", fontsize=6, color=color,
                            rotation=45)
    fs.ref_hline(ax, 1.0, label=r"$\rho=1$")
    ax.plot([-0.35, 1.45], [meta["rho_star_sl"]] * 2, color=fs.VERMILLION,
            ls="--", lw=1.0, label=r"$\rho_*$")
    ax.plot([2.05, 3.75], [meta["rho_star_vdp"]] * 2, color=fs.VERMILLION,
            ls="--", lw=1.0)
    ax.set_xticks([0.0, 1.0, 2.4, 3.4])
    ax.set_xticklabels(["SL\nperiodic", "SL\nlinear",
                        "VdP\nperiodic", "VdP\nlinear"], fontsize=7)
    ax.set_ylabel(r"$\rho(M)=\max_i|\lambda_i|$")
    ax.set_ylim(5e-3, 8)
    fs.legend_below(ax, ncol=3, fontsize=6.5)

    fs.save(fig, "fig_cert_scatter")
    print("fig_cert_scatter.pdf written")


if __name__ == "__main__":
    main()
