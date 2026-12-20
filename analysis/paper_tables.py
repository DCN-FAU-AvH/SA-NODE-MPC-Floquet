"""Compute Section 5 tables from the original case files.

We use no values from the manuscript or aggregate tables. The order of
aggregation matters: initial states, then observation draws, then fit seeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .figures import pick
from .records import load, median, read, require, verify

SEEDS = (42, 123, 2026)
BIASES = (-1, 0, 1)
NAMES = {"sa": "SA-NODE", "time": "NODE", "auto": "Autonomous"}


def one(rows, **kw):
    """Refuse ambiguity across checkpoints, seeds or observation modes."""
    matches = pick(rows, **kw)
    require(
        len(matches) == 1, f"Expected exactly one case for {kw}, got {len(matches)}"
    )
    return matches[0]


def fitted(rows, expected=SEEDS, **kw):
    selected = sorted(pick(rows, **kw), key=lambda r: r["seed"])
    require(
        [r["seed"] for r in selected] == list(expected), f"Incorrect seed set: {kw}"
    )
    return selected


def raw_scores(root, stage):
    """Keep row identity for looking up state arrays in the same case directory."""
    runs = []
    for i, case in enumerate(verify(root / stage)["cases"]):
        folder = root / stage / f"{i:03d}"
        for row in read(folder / "scores.csv"):
            require(
                all(case[k] == row[k] for k in case.keys() & row.keys()), str(folder)
            )
            runs.append({**case, **row, "folder": folder})
    return runs


@dataclass
class Study:
    replay: Path
    duffing: Path
    osc: list
    sweep: list
    burgers: list
    costs: list
    frozen: list
    clock: list


def study(root):
    replay = verify(root / "replay")["cases"]
    original = root / "replay" / f"{replay.index(one(replay, name='duffing')):03d}"
    h = verify(root / "holdout")["cases"].index(dict(task="oscillator", name="duffing"))
    obs = raw_scores(root, "osc_score")
    rom = raw_scores(root, "burgers_score")

    def metrics(stage):
        cases = verify(root / stage)["cases"]
        return [
            {**c, **load(root / stage / f"{i:03d}" / "metrics.json")}
            for i, c in enumerate(cases)
        ]

    costs = metrics("burgers_fit")
    frozen = raw_scores(root, "encoding")
    clock = pick(raw_scores(root, "period_score"), selector="valid")
    require(len(frozen) == 480 and len(clock) == 30, "Incomplete period study")

    def main(rows, n):
        out = pick(
            rows, split="blind", selector="best", status="ok", full_coverage=True
        )
        require(all(r["n"] == n for r in out), "Wrong number of held-out states")
        return out

    return Study(
        original,
        root / "holdout" / f"{h:03d}" / "truth.npy",
        main(obs, 512),
        metrics("horizons"),
        main(rom, 256),
        costs,
        frozen,
        clock,
    )


def line(*cells):
    return " & ".join(str(c) for c in cells) + r" \\"


def tabular(fmt, headers, lines):
    return "\n".join(
        [
            r"\begin{tabular}{@{}" + fmt + "@{}}",
            r"\toprule",
            *headers,
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )


def oscillators(data):
    headings = [
        line("System", "Fit", "Field", "$n$", "Free", "Reset", "$Q_{95}$", r"Pass (\%)")
    ]
    rows = []
    for name in ("pendulum", "duffing"):
        label = "Pendulum" if name == "pendulum" else "Duffing"
        for design, tag in [
            ("common", "Local"),
            ("global", "Global"),
            ("adaptive", "Adaptive"),
        ]:
            for model, field in NAMES.items():
                if model == "auto" and (
                    design == "common" or (design == "adaptive" and name == "duffing")
                ):
                    continue
                args = dict(name=name, design=design, model=model, substeps=1)
                reset = fitted(data.osc, mode="data", **args)
                free = fitted(data.osc, mode="free", **args)
                counts = [r["n_obs"] for r in reset]
                n = (
                    str(counts[0])
                    if len(set(counts)) == 1
                    else "/".join(map(str, counts))
                )
                rows.append(
                    line(
                        label,
                        tag,
                        field,
                        n,
                        f"{median(free, 'median'):.5f}",
                        f"{median(reset, 'median'):.5f}",
                        f"{median(reset, 'p95'):.5f}",
                        f"{100 * median(reset, 'pass_rate'):.2f}",
                    )
                )
                label = tag = ""
            rows.append(r"\addlinespace[2pt]")
        rows[-1] = r"\midrule"
    return tabular("lllcrrrr", headings, rows[:-1])


def observations(data):
    r = pick(data.osc, name="pendulum", design="adaptive", model="sa", substeps=1)
    headings = [
        line("Observations", "$n$", "Median", "$Q_{95}$", r"Pass (\%)", "Final median")
    ]
    rows = []
    for mode, name in [
        ("data", "Exact"),
        ("sparse", "Every other"),
        ("noise", r"$1\%$ noise"),
        ("free", "None"),
    ]:
        selected = []
        for seed in SEEDS:
            draws = pick(r, mode=mode, seed=seed)
            expected = list(range(1, 11)) if mode == "noise" else [0]
            require(sorted(v["draw"] for v in draws) == expected, "Draws")
            keys = ("median", "p95", "pass_rate", "terminal_median", "n_obs")
            selected.append({k: median(draws, k) for k in keys})
        n = "/".join(str(int(v["n_obs"])) for v in selected) if mode != "free" else "0"
        rows.append(
            line(
                name,
                n,
                f"{median(selected, 'median'):.5f}",
                f"{median(selected, 'p95'):.5f}",
                f"{100 * median(selected, 'pass_rate'):.2f}",
                f"{median(selected, 'terminal_median'):.5f}",
            )
        )
    return tabular("lcrrrr", headings, rows)


def horizons(data):
    tests = [fitted(data.sweep, min_steps=5, horizon=t) for t in range(5, 61, 5)]
    require(all(r["coverage"] == 1 for runs in tests for r in runs), "Incomplete sweep")
    headings = [line("$T$", *range(5, 61, 5))]
    rows = [
        line(r"$N_{\min}$", *(min(r["n_windows"] for r in runs) for runs in tests)),
        line("$N$", *(int(median(runs, "n_windows")) for runs in tests)),
        line(r"$N_{\max}$", *(max(r["n_windows"] for r in runs) for runs in tests)),
        line("$E$", *(f"{median(runs, 'train_peak'):.2f}" for runs in tests)),
    ]
    return tabular("l*{12}{r}", headings, rows)


def burgers(data):
    headings = [
        line(
            "Field",
            "$d$",
            "Parameters",
            "Time (s)",
            "Closed",
            "Learned",
            "Reset",
            "Free",
            "Projected",
        )
    ]
    rows = []
    configs = [
        ("common", "sa", 8),
        ("common", "sa", 16),
        ("common", "time", 16),
        ("common", "sa", 32),
        ("adaptive", "sa", 16),
    ]
    for design, model, dim in configs:
        args = dict(d=dim, model=model, design=design)
        cost = fitted(data.costs, **args)
        require(all(r["complete"] for r in cost), "Uncovered horizon in Burgers table")
        if design == "common":
            require(all(r["windows"] == 5 for r in cost), "Unexpected common partition")
        scores = pick(data.burgers, substeps=4, **args)
        obs = fitted(scores, mode="data")
        require(
            all(r["n_obs"] == fit["windows"] - 1 for r, fit in zip(obs, cost)),
            "Wrong observation count",
        )
        closed = np.median([r["truncation_rms"] / r["reference_rms"] for r in obs])
        total = [
            median(fitted(scores, mode=mode), "total_relative")
            for mode in ("data", "free", "projected")
        ]
        if design == "adaptive":
            rows.append(r"\midrule")
        rows.append(
            line(
                NAMES[model] + (r"$^{*}$" if design == "adaptive" else ""),
                dim,
                f"{median(cost, 'params'):,.0f}",
                f"{median(cost, 'fit_seconds'):,.0f}",
                *(
                    f"{100 * v:.3f}"
                    for v in (closed, median(obs, "rom_relative"), *total)
                ),
            )
        )
    return tabular("lrrrrrrrr", headings, rows)


def encoding(data):
    headings = [
        r" & & \multicolumn{3}{c}{Without penalty} & \multicolumn{3}{c}{With penalty} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        line(
            "System",
            "Clock",
            "$\\rho(M)$",
            "$<1$",
            "$E_{100}$",
            "$\\rho(M)$",
            "$<1$",
            "$E_{100}$",
        ),
    ]
    rows = []
    for name, title in [
        ("stuart_landau", "Stuart--Landau"),
        ("van_der_pol", "van der Pol"),
    ]:
        for enc, label in [("periodic", "Periodic"), ("linear", "Restarted")]:
            cells = []
            for arm in "AB":
                r = fitted(
                    data.frozen,
                    expected=range(15),
                    condition=arm,
                    percent=0,
                    system=name,
                    encoding=enc,
                )
                require(
                    all(q.get("rho") is not None for q in r),
                    f"Undefined return spectrum: {name}, {enc}, {arm}",
                )
                complete = [q for q in r if q.get("peak_100") is not None]
                require(
                    bool(complete),
                    f"No completed 100-period trajectory: {name}, {enc}, {arm}",
                )
                require(
                    all(bool(q["escaped"]) == (q.get("peak_100") is None) for q in r),
                    "A full-horizon peak must be absent exactly for escaped runs",
                )
                cells.extend(
                    [
                        f"{median(r, 'rho'):.4f}",
                        f"{sum(q['rho'] < 1 for q in r)}/15",
                        f"{median(complete, 'peak_100'):.4f}",
                    ]
                )
            rows.append(line(title, label, *cells))
            title = ""
        rows.append(r"\midrule")
    return tabular("llrrrrrr", headings, rows[:-1])


def refits(data):
    headings = [
        line("Bias", r"$\rho(M)$", r"$\Delta\rho$", r"$d_H$", r"$E_{100}$", "Turns"),
    ]
    rows = []
    for b in BIASES:
        a, c = [
            fitted(data.clock, expected=range(5), percent=b, condition=k) for k in "AB"
        ]
        require(
            all(q["deployment_complete"] and q["closed"] for q in a + c), "Clock pair"
        )

        def pair(key, nd, arms=(a, c)):
            values = (median(r, key) for r in arms)
            return " / ".join(f"${v:.{nd}f}$" for v in values)

        change = np.median([y["rho"] - x["rho"] for x, y in zip(a, c)])
        tag = "$" + f"{b:+d}" + r"\%$" if b else r"$0\%$"
        rows.append(
            line(
                tag,
                pair("rho", 4),
                "$" + f"{change:.4f}" + "$",
                pair("geometry", 5),
                pair("peak_100", 4),
                pair("drift_100", 3),
            )
        )
    return tabular("crrrrr", headings, rows)


def paired_intervals(data):
    """Conditional paired resampling for the six common-grid reset comparisons."""
    for name in ("pendulum", "duffing"):
        for seed in SEEDS:
            peaks = []
            for model in ("sa", "time"):
                trial = one(
                    data.osc,
                    name=name,
                    model=model,
                    design="common",
                    mode="data",
                    substeps=1,
                    seed=seed,
                )
                values = pick(read(trial["folder"] / "per_ic.csv"), mode="data")
                require(
                    [v["ic"] for v in values] == list(range(512)),
                    "Unpaired test starts",
                )
                peak = np.array([v["peak"] for v in values])
                np.testing.assert_allclose(np.median(peak), trial["median"], rtol=1e-10)
                peaks.append(peak)
            a, b = peaks
            draws = np.random.default_rng(116012).integers(len(a), size=(2000, len(a)))
            diff = np.median(a[draws], axis=1) - np.median(b[draws], axis=1)
            lower, upper = np.quantile(diff, [0.025, 0.975])
            yield dict(
                name=name,
                seed=seed,
                sa_minus_node=np.median(a) - np.median(b),
                lower=lower,
                upper=upper,
            )


def tables(data):
    """Stable table names allow direct comparison with the typeset manuscript."""
    return {
        f.__name__: f(data)
        for f in (oscillators, observations, horizons, burgers, encoding, refits)
    }


def comparison(folder):
    """Check all saved states at the actual sampling times, including switch traces."""
    scores = load(folder / "results.json")
    with np.load(folder / "trajectories.npz", allow_pickle=False) as data:
        n = len(data["switch_times"]) - 1
        require(n == scores["mpc_num_windows"], "Number of fields")
        np.testing.assert_allclose(data["t"], np.linspace(0, 8 * scores["T_lc"], 801))
        np.testing.assert_allclose(data["switch_times"], scores["switch_times"])
        out = dict(n=n)
        for k in ("mpc", "floquet"):
            error = np.linalg.norm(data[k] - data["truth"], axis=1)
            np.testing.assert_allclose(error, data[k + "_err"], rtol=2e-12, atol=2e-14)
            out[k] = [float(error.max()), float(error[-1])]
        np.testing.assert_allclose(out["mpc"][0], scores["mpc_sup_err_left_limit"])
        out.update(rho=scores["floquet_lam_max"], det=scores["floquet_det_M"])
    return out


def comparison_table(root):
    verify(root / "comparison")
    a = comparison(root / "comparison" / "000")
    require(a["rho"] is not None and a["det"] is not None, "No comparison spectrum")
    m, f = a["mpc"], a["floquet"]
    terminal = f"{m[1] * 1e3:.1f}"
    return "\n".join(
        (
            r"\begin{tabular}{lcc}",
            r"\toprule",
            r" & MPC-type SA-NODE & Floquet--SA-NODE \\",
            r"\midrule",
            rf"models trained & {a['n']} & 1 \\",
            r"evaluation & data-IC resets & observation-free, time-periodic \\",
            rf"$\sup_t\|e(t)\|$ & {m[0]:.3f} & {f[0]:.3f} \\",
            r"$\|e(8\That)\|$ & $" + terminal + rf"\times 10^{{-3}}$ & {f[1]:.3f} \\",
            rf"$\rho(M)$ & -- & {a['rho']:.3f} \\",
            rf"$\det M$ & -- & {a['det']:.3f} \\",
            r"\bottomrule",
            r"\end{tabular}",
        )
    )
