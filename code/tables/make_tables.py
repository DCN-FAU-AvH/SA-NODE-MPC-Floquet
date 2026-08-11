"""Generate paper/generated/*.tex from results JSON.

numbers.tex          one \newcommand per number quoted in the paper's prose
tab_budget.tex       N(T) and N(eps) table body (P2 + P3)
tab_floquet_cert.tex certification table body (F1)
tab_head2head.tex    head-to-head table body (C1)

The paper never hard-codes a number: prose uses the macros, tables input
the bodies.  Rerunning the pipeline regenerates everything.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
STAGE = os.environ.get("STAGE", "full")
RESULTS = CODE / "results" / STAGE
# Written into the paper tree when this repository sits next to it, and
# into code/generated/ otherwise (standalone clone of the code release).
GEN = (CODE.parent / "paper" / "generated"
       if (CODE.parent / "paper").is_dir() else CODE / "generated")
GEN.mkdir(parents=True, exist_ok=True)


def rj(exp: str) -> dict:
    with (RESULTS / exp / "results.json").open() as fh:
        return json.load(fh)


def fmt(x, d=3):
    if x is None:
        return "--"
    return f"{float(x):.{d}f}"


def fmt_int(x):
    return str(int(x))


def fmt_sci(x):
    """LaTeX scientific notation: 2.4\times 10^{-4} (math-mode body)."""
    from math import floor, log10

    x = float(x)
    if x == 0:
        return "0"
    e = int(floor(log10(abs(x))))
    m = x / 10 ** e
    return f"{m:.1f}\\times 10^{{{e}}}"


def main() -> None:
    p1 = rj("P1_pendulum")
    p2 = rj("P2_NvsT")
    p3 = rj("P3_eps_sweep")
    p4 = rj("P4_duffing")
    f1 = rj("F1_certification")
    p5 = rj("P5_predicted_ic")
    c1 = rj("C1_head2head")
    try:
        f3 = rj("F3_oscillation")
    except FileNotFoundError:
        f3 = None

    # ------------------------------------------------------------------ #
    #  numbers.tex                                                       #
    # ------------------------------------------------------------------ #
    n: dict[str, str] = {}

    def ll_sup(exp: str) -> float:
        """Left-limit sup, from experiments/recompute_left_limit.py.

        Reads the per-sample series so it works for the sweep subdirectories,
        which carry no results.json.  Uncovered samples are blank and skipped.
        """
        import csv as _csv
        with (RESULTS / exp / "err_series_left_limit.csv").open() as fh:
            v = [float(r["mpc_err_left_limit"]) for r in _csv.DictReader(fh)
                 if r["mpc_err_left_limit"] != ""]
        return max(v)

    def sup_err(exp: str) -> float:
        """Composite sup error over [0,T], i.e. max_k eps_k^win.

        NOT the maximum of the stored data-IC array: at an interior switch
        time the next window has already reset to the data, so that array is
        exact there and misses the left limit, which is where the per-window
        error peaks.  See MPCSANODE.trajectory_left_limit.
        """
        import csv as _csv
        with (RESULTS / exp / "per_window.csv").open() as fh:
            return max(float(r["err_Linfty_in_window"]) for r in _csv.DictReader(fh))

    # P1
    n["NumPOneN"] = fmt_int(p1["num_windows"])
    n["NumPOneErr"] = fmt(sup_err("P1_pendulum"), 3)
    n["NumPOneMonoSA"] = fmt(p1["mono_sa_err_Linfty"], 2)
    n["NumPOneMonoNODE"] = fmt(p1["mono_node_err_Linfty"], 2)
    n["NumPOneOvershootPct"] = fmt(
        100 * (sup_err("P1_pendulum") - 0.5) / 0.5, 1
    )
    n["NumPOneParams"] = fmt_int(p1["mpc_total_params"])
    # baseline error as a multiple of the tolerance eps = 0.5
    n["NumPOneMonoSARatio"] = fmt(p1["mono_sa_err_Linfty"] / 0.5, 1)
    n["NumPOneMonoNODERatio"] = fmt(p1["mono_node_err_Linfty"] / 0.5, 1)
    # P2
    n["NumPTwoSlope"] = fmt(p2["fit_slope"], 2)
    n["NumPTwoIntercept"] = f"{float(p2['fit_intercept']):+.2f}"
    n["NumPTwoR"] = fmt(p2["pearson_r"], 3)
    for r in p2["rows"]:
        n[f"NumPTwoNat{_roman(int(r['T']))}"] = fmt_int(r["N"])
    _p2rows = sorted(p2["rows"], key=lambda r: float(r["T"]))
    _p2N = [int(r["N"]) for r in _p2rows]
    _incs = [_p2N[i + 1] - _p2N[i] for i in range(len(_p2N) - 1)]
    n["NumPTwoIncrements"] = (
        ", ".join(str(x) for x in _incs[:-1]) + f", and {_incs[-1]}"
        if len(_incs) > 1 else str(_incs[0]))
    n["NumPTwoErrFirst"] = fmt(ll_sup("P2_NvsT/T5"), 2)
    n["NumPTwoErrLast"] = fmt(ll_sup("P2_NvsT/T20"), 2)
    # P3
    n["NumPThreeNs"] = "(" + ",\\,".join(fmt_int(r["N"]) for r in p3["rows"]) + ")"
    n["NumPThreeCap"] = fmt_int(p3["max_segments"])
    # cap-saturated failure: the sweep rows whose count reaches the cap do
    # not cover the horizon; expose the composite error and the eps set.
    cap = int(p3["max_segments"])
    fail = sorted((r for r in p3["rows"] if int(r["N"]) >= cap),
                  key=lambda r: -float(r["eps"]))
    if fail:
        # The old pipeline compared the truth against a zero-filled uncovered
        # tail, which is not a prediction error.  Report the covered-part sup
        # and the uncovered fraction instead.
        import csv as _csv
        _tags = [fmt(r["eps"], 2).rstrip("0").rstrip(".") for r in fail]
        _sups, _unc = [], []
        for tg in _tags:
            with (RESULTS / "P3_eps_sweep" / f"eps{tg}" /
                  "err_series_left_limit.csv").open() as fh:
                rows = list(_csv.DictReader(fh))
            _sups.append(max(float(r["mpc_err_left_limit"]) for r in rows
                             if r["mpc_err_left_limit"] != ""))
            _unc.append(min(float(r["t"]) for r in rows if r["covered"] == "0"))
        n["NumPThreeErrCap"] = fmt(max(_sups), 2)
        n["NumPThreeUncovT"] = fmt(min(_unc), 1)
        _js = [{"mpc_err_Linfty_left_limit": v} for v in _sups]
        n["NumPThreeEpsFail"] = "\\text{ and }".join(
            fmt(r["eps"], 2).rstrip("0").rstrip(".") for r in fail)
        # per-tolerance ratio err/eps and last covered switch time
        # (from the per-window log); the error is eps-independent once the
        # cap binds, so the ratio grows as eps shrinks.
        n["NumPThreeErrRatioHi"] = fmt_int(
            round(_js[0]["mpc_err_Linfty_left_limit"] / float(fail[0]["eps"])))
        n["NumPThreeErrRatioLo"] = fmt_int(
            round(_js[-1]["mpc_err_Linfty_left_limit"] / float(fail[-1]["eps"])))
        taus = []
        for r in fail:
            pw = RESULTS / "P3_eps_sweep" / f"eps{fmt(r['eps'],2).rstrip('0').rstrip('.')}" / "per_window.csv"
            if pw.exists():
                with pw.open() as fh:
                    rows = list(csv.DictReader(fh))
                if rows:
                    taus.append(max(float(x["t_end"]) for x in rows))
        if taus:
            n["NumPThreeTauCap"] = fmt(max(taus), 1)     # largest, still < T
            n["NumPThreeTauCapLo"] = fmt(min(taus), 1)
    # P4
    n["NumPFourN"] = fmt_int(p4["num_windows"])
    n["NumPFourErr"] = fmt(sup_err("P4_duffing"), 3)
    n["NumPFourOvershootPct"] = fmt(
        100 * (sup_err("P4_duffing") - 0.5) / 0.5, 1
    )
    n["NumPFourMonoSA"] = fmt(p4["mono_sa_err_Linfty"], 2)
    n["NumPFourMonoNODE"] = fmt(p4["mono_node_err_Linfty"], 2)
    n["NumPFourMonoSARatio"] = fmt(p4["mono_sa_err_Linfty"] / 0.5, 1)
    n["NumPFourMonoNODERatio"] = fmt(p4["mono_node_err_Linfty"] / 0.5, 1)
    n["NumPFourParams"] = fmt_int(p4["mpc_total_params"])
    # measured exponential growth rate of the pendulum NODE baseline
    # (least-squares fit of log err on the growth phase; used in Sec 5.3)
    import numpy as _np
    with (RESULTS / "P1_pendulum" / "err_series.csv").open() as fh:
        _rows = list(csv.DictReader(fh))
    _t = _np.array([float(r["t"]) for r in _rows])
    _e = _np.array([float(r["mono_node_err"]) for r in _rows])
    _m = (_t > 0.2) & (_t < 6.0) & (_e > 1e-8)
    _slope = _np.polyfit(_t[_m], _np.log(_e[_m]), 1)[0]
    _r = _np.corrcoef(_t[_m], _np.log(_e[_m]))[0, 1]
    # realized mesh of the adaptive partitions (the mesh condition of the
    # partition assumption, verified a posteriori on the produced partitions)
    _p1_sw = p1["switch_times"]
    n["NumPOneMesh"] = fmt(max(b - a for a, b in zip(_p1_sw[:-1], _p1_sw[1:])), 2)
    _p2_mesh = []
    for _d in sorted((RESULTS / "P2_NvsT").glob("T*/per_window.csv")):
        with _d.open() as fh:
            _p2_mesh.append(max(float(r["window_length"])
                                for r in csv.DictReader(fh)))
    n["NumPTwoMeshMax"] = fmt(max(_p2_mesh), 2)
    n["NumPFivePredSup"] = fmt(p5["pred_ic_sup_err"], 2)
    n["NumPFivePredOverEps"] = fmt(p5["pred_over_eps"], 1)
    n["NumPFiveDataSup"] = fmt(p5["data_ic_sup_err"], 2)
    n["NumPOneNodeGrowth"] = fmt(_slope, 2)
    n["NumPOneNodeGrowthR"] = fmt(_r, 2)
    # F1 (2x2: system x encoding x loss condition)
    s = f1["summary"]
    for sys_key, tag in [("stuart_landau", "SL"), ("van_der_pol", "VdP")]:
        for enc, etag in [("periodic", "Per"), ("linear", "Lin")]:
            for cond in ("A", "B"):
                cell = s[f"{sys_key}_{enc}_{cond}"]
                c = cell["classes"]
                tot = c["certified"] + c["stable"] + c["unstable"]
                n[f"NumFOne{tag}{etag}Cert{cond}"] = f"{c['certified']}/{tot}"
                n[f"NumFOne{tag}{etag}Unst{cond}"] = f"{c['unstable']}/{tot}"
                # transverse contraction rho(M) < 1: the hypothesis of the
                # long-horizon theorem, distinct from meeting the threshold
                n[f"NumFOne{tag}{etag}Contract{cond}"] = f"{tot - c['unstable']}/{tot}"
                n[f"NumFOne{tag}{etag}DetPass{cond}"] = f"{cell['n_det_pass']}/{tot}"
                n[f"NumFOne{tag}{etag}LamMed{cond}"] = fmt(cell["lam_max_median"], 3)
                n[f"NumFOne{tag}{etag}LamMax{cond}"] = fmt(cell["lam_max_max"], 3)
                n[f"NumFOne{tag}{etag}DetMed{cond}"] = fmt_sci(cell["rho_median"])
    _contract = sum(v["classes"]["certified"] + v["classes"]["stable"]
                    for v in s.values())
    n["NumFOneContractTotal"] = fmt_int(_contract)
    n["NumFOnePeriods"] = fmt_int(f1["n_periods"])
    n["NumFOneSeeds"] = fmt_int(f1["n_seeds"])
    n["NumFOneRuns"] = fmt_int(8 * int(f1["n_seeds"]))   # 2 systems x 2 encodings x 2 conditions
    # salient scalars for the Results prose
    n["NumFOneSLLinMedA"] = fmt(s["stuart_landau_linear_A"]["rho_median"], 2)
    n["NumFOneSLLinRhoMaxA"] = fmt(s["stuart_landau_linear_A"]["rho_max"], 2)
    n["NumFOneVdPLinRhoMaxA"] = fmt(s["van_der_pol_linear_A"]["rho_max"], 2)
    n["NumFOneVdPLinRhoMaxB"] = fmt(s["van_der_pol_linear_B"]["rho_max"], 2)
    n["NumFOneVdPLinErrMaxA"] = fmt_int(round(s["van_der_pol_linear_A"]["final_err_max"]))
    n["NumFOneVdPLinErrMaxB"] = fmt(s["van_der_pol_linear_B"]["final_err_max"], 2)
    n["NumFOneVdPPerRhoMax"] = fmt(
        max(s["van_der_pol_periodic_A"]["rho_max"],
            s["van_der_pol_periodic_B"]["rho_max"]), 3)
    n["NumFOneVdPPerMedA"] = fmt(s["van_der_pol_periodic_A"]["rho_median"], 3)
    n["NumFOneSLPerMedA"] = fmt_sci(s["stuart_landau_periodic_A"]["rho_median"])
    n["NumFOneVdPPerErrMax"] = fmt(
        max(s["van_der_pol_periodic_A"]["final_err_max"],
            s["van_der_pol_periodic_B"]["final_err_max"]), 2)
    # F3 (oscillation measurement; optional)
    if f3 is not None:
        for sys_key, tag in [("stuart_landau", "SL"), ("van_der_pol", "VdP")]:
            for var, vtag in [("plain", "Plain"), ("penalized", "Pen")]:
                d = f3[sys_key][var]
                n[f"NumOsc{tag}{vtag}"] = fmt(d["eta_c0"], 3)
                n[f"NumOsc{tag}{vtag}Cone"] = fmt(d["eta_c1"], 2)
                n[f"NumOsc{tag}{vtag}Rel"] = fmt(d["eta_over_supf"], 2)
                n[f"NumOsc{tag}{vtag}Eps"] = fmt_sci(d["one_period_flow_err"])
                n[f"NumOsc{tag}{vtag}Rho"] = (
                    fmt_sci(d["rho_final"]) if d["rho_final"] is not None
                    and d["rho_final"] < 0.01 else fmt(d["rho_final"], 3)
                )
                mo = d.get("monodromy")
                if mo is not None:
                    n[f"NumMono{tag}{vtag}Max"] = fmt(mo["lam_max"], 3)
                    n[f"NumMono{tag}{vtag}Min"] = fmt(mo["lam_min"], 3)
                    n[f"NumMono{tag}{vtag}Det"] = (
                        fmt_sci(mo["det_M"]) if abs(mo["det_M"]) < 0.01
                        else fmt(mo["det_M"], 3))

    # C1
    n["NumCOneTLC"] = fmt(c1["T_lc"], 4)
    n["NumCOneWindows"] = fmt_int(c1["mpc_num_windows"])
    n["NumCOneMPCSup"] = fmt(c1["mpc_sup_err"], 3)
    n["NumCOneMPCFinal"] = fmt_sci(c1["mpc_final_err"])
    n["NumCOneFLRho"] = fmt(c1["floquet_rho"], 3)
    n["NumCOneFLLamMax"] = fmt(c1["floquet_lam_max"], 3)
    n["NumCOneFLSup"] = fmt(c1["floquet_sup_err"], 3)
    n["NumCOneFLFinal"] = fmt(c1["floquet_final_err"], 3)
    n["NumCOneMPCWall"] = fmt_int(round(c1["mpc_wall_sec"]))
    n["NumCOneFLWall"] = fmt_int(round(c1["floquet_wall_sec"]))

    # ---- F4: the orbital guarantee for the deployed architecture ---------- #
    f4 = rj("F4_orbital")
    for tag, key in (("SL", "stuart_landau"), ("VdP", "van_der_pol")):
        d = f4[key]
        n[f"NumFFour{tag}EpsGamma"] = fmt_sci(d["median_eps_gamma"])
        n[f"NumFFour{tag}EpsTube"] = fmt(d["median_eps_tube"], 2)
        n[f"NumFFour{tag}Diam"] = fmt(d["diam_gamma"], 2)
        n[f"NumFFour{tag}Ratio"] = fmt_int(
            round(d["median_eps_tube"] / d["median_eps_gamma"]))
        n[f"NumFFour{tag}Obstruction"] = fmt(d["median_obstruction_rhs"], 2)
    n["NumFFourModels"] = fmt_int(f4["n_models"])
    sw = {(r["system"], r["phase_frac"]): r for r in f4["phase_sweep"]}
    for tag, key in (("SL", "stuart_landau"), ("VdP", "van_der_pol")):
        for lbl, fr in (("Zero", 0.0), ("Half", 0.5)):
            r = sw[(key, fr)]
            n[f"NumFFour{tag}Sup{lbl}"] = fmt(r["sup_err"], 2)
            n[f"NumFFour{tag}Dist{lbl}"] = fmt_sci(r["final_dist_gamma"])

    # ---- A1 supplements: P5 envelope, Thm 4.22 transient, global q ------- #
    a1 = rj("A1_supplements")
    n["NumAOneLbar"] = fmt_int(round(a1["p5_envelope"]["Lbar"]))
    n["NumAOneEnvLog"] = fmt_int(round(a1["p5_envelope"]["log10_envelope"]))
    # obstruction lower bounds evaluated at the SAMPLED q (representative
    # models), not at the ablation-median rho(M)
    _diams = {"stuart_landau": 0.6325, "van_der_pol": 4.7419}
    n["NumAOneObsQSL"] = fmt(0.5 * (1 - a1["q_stuart_landau"]["q_max"]) * _diams["stuart_landau"], 2)
    n["NumAOneObsQVdP"] = fmt(0.5 * (1 - a1["q_van_der_pol"]["q_max"]) * _diams["van_der_pol"], 2)
    n["NumAOneDecaySL"] = fmt(a1["transient_stuart_landau"]["median_ratio"], 3)
    n["NumAOneDecayVdP"] = fmt(a1["transient_van_der_pol"]["median_ratio"], 3)
    n["NumAOneQSL"] = fmt(a1["q_stuart_landau"]["q_max"], 3)
    n["NumAOneQVdP"] = fmt(a1["q_van_der_pol"]["q_max"], 3)

    # ---- F0 autonomous arm: negative diagnostic --------------------------- #
    # The fixed-point re-analysis (reanalyze_F0.py) finds NO certifiable
    # closed orbit in any run: the section fixed-point solve fails on every
    # Stuart--Landau seed and no van der Pol run has a usable attractor.
    f0fp = json.loads((RESULTS / "F0_autonomous" / "reanalysis.json").read_text())
    import csv as _csv2, numpy as _np2
    with (RESULTS / "F0_autonomous" / "per_seed.csv").open() as fh:
        _f0rows = [r for r in _csv2.DictReader(fh)]
    _sl = [r for r in _f0rows if r["system"] == "stuart_landau" and r.get("failed") != "1"]
    n["NumFZeroN"] = fmt_int(f0fp["n"])
    n["NumFZeroOk"] = fmt_int(f0fp["n_ok"])
    n["NumFZeroSLEpsLo"] = fmt(min(float(r["eps_tube"]) for r in _sl), 2)
    n["NumFZeroSLEpsHi"] = fmt(max(float(r["eps_tube"]) for r in _sl), 1)

    # ---- W0 width sweep --------------------------------------------------- #
    w0 = rj("W0_width")
    n["NumWZeroSlope"] = fmt(w0["loglog_slope"], 2)
    n["NumWZeroCorr"] = fmt(abs(w0["corr"]), 2)

    with (GEN / "numbers.tex").open("w") as fh:
        fh.write("%% AUTO-GENERATED by tables/make_tables.py -- do not edit.\n")
        for k, v in sorted(n.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # ------------------------------------------------------------------ #
    #  table bodies                                                      #
    # ------------------------------------------------------------------ #
    with (GEN / "tab_budget.tex").open("w") as fh:
        fh.write("%% AUTO-GENERATED\n")
        Ts = [f"${int(r['T'])}$" for r in p2["rows"]]
        Ns = [fmt_int(r["N"]) for r in p2["rows"]]
        errs = [fmt(ll_sup(f"P2_NvsT/T{int(r['T'])}"), 2)
                for r in p2["rows"]]
        fh.write("\\begin{tabular}{l" + "c" * len(Ts) + "}\n\\toprule\n")
        fh.write("$T$ & " + " & ".join(Ts) + " \\\\\n\\midrule\n")
        fh.write("$N$ & " + " & ".join(Ns) + " \\\\\n")
        fh.write("$\\mathrm{err}_{L^\\infty}$ & " + " & ".join(errs)
                 + " \\\\\n\\bottomrule\n\\end{tabular}\n")

    with (GEN / "tab_floquet_cert.tex").open("w") as fh:
        fh.write("%% AUTO-GENERATED\n")
        fh.write("\\begin{tabular}{llccccccc}\n\\toprule\n")
        fh.write("System & encoding & $\\rho_*$ & "
                 "\\multicolumn{3}{c}{without $\\LF$} & "
                 "\\multicolumn{3}{c}{with $\\LF$} \\\\\n")
        fh.write("\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n")
        fh.write(" & & & med.\\ $\\rho(M)$ & ${<}1$ & ${\\leq}\\rho_*$ & "
                 "med.\\ $\\rho(M)$ & ${<}1$ & ${\\leq}\\rho_*$ \\\\\n"
                 "\\midrule\n")
        for sys_name, tag, rs in [("Stuart--Landau", "SL", f1["rho_star_sl"]),
                                  ("Van der Pol", "VdP", f1["rho_star_vdp"])]:
            for enc, etag in [("periodic", "Per"), ("linear", "Lin")]:
                label = sys_name if enc == "periodic" else ""
                rcol = fmt(rs, 2) if enc == "periodic" else ""
                fh.write(
                    f"{label} & {enc} & {rcol} & "
                    f"{n[f'NumFOne{tag}{etag}LamMedA']} & "
                    f"{n[f'NumFOne{tag}{etag}ContractA']} & "
                    f"{n[f'NumFOne{tag}{etag}CertA']} & "
                    f"{n[f'NumFOne{tag}{etag}LamMedB']} & "
                    f"{n[f'NumFOne{tag}{etag}ContractB']} & "
                    f"{n[f'NumFOne{tag}{etag}CertB']} \\\\\n"
                )
        fh.write("\\bottomrule\n\\end{tabular}\n")

    with (GEN / "tab_head2head.tex").open("w") as fh:
        fh.write("%% AUTO-GENERATED\n")
        fh.write("\\begin{tabular}{lcc}\n\\toprule\n")
        fh.write(" & MPC--SA-NODE & Floquet--SA-NODE \\\\\n\\midrule\n")
        fh.write(f"models trained & {n['NumCOneWindows']} & 1 \\\\\n")
        fh.write("evaluation & data-IC resets & "
                 "observation-free, time-periodic \\\\\n")

        fh.write(f"$\\sup_t\\|e(t)\\|$ & {n['NumCOneMPCSup']} & "
                 f"{n['NumCOneFLSup']} \\\\\n")
        fh.write(f"$\\|e(8T_{{\\mathrm{{LC}}}})\\|$ & ${n['NumCOneMPCFinal']}$ & "
                 f"{n['NumCOneFLFinal']} \\\\\n")
        fh.write(f"$\\rho(M)$ & -- & {n['NumCOneFLLamMax']} \\\\\n")
        fh.write(f"$\\tilde\\rho_T=\\det M$ & -- & {n['NumCOneFLRho']} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    print(f"generated {len(n)} macros + 4 table bodies -> {GEN}")


def _roman(x: int) -> str:
    return {5: "Five", 10: "Ten", 15: "Fifteen", 20: "Twenty", 25: "TwentyFive"}.get(
        x, f"X{x}"
    )


if __name__ == "__main__":
    main()
