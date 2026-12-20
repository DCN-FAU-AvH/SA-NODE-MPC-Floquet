"""Run one experiment, list the design or run all stages in dependency order."""

from __future__ import annotations

import argparse
import importlib
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

# Each worker owns a single CPU thread. Set this before importing NumPy or PyTorch.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import torch  # noqa: E402

from sanode.io import ROOT, digest, environment, json_write, peak_mib, settings  # noqa: E402

STAGES = (
    "replay",
    "pendulum_checks",
    "horizons",
    "osc_fixed",
    "osc_switch",
    "burgers_fit",
    "period_fit",
    "holdout",
    "fine_grid",
    "osc_score",
    "burgers_score",
    "burgers_grid",
    "encoding",
    "autonomous",
    "period_score",
    "comparison",
)
MODULES = {
    "osc_fixed": "oscillator_fit",
    "osc_switch": "oscillator_fit",
    "osc_score": "window_score",
    "burgers_score": "window_score",
}
CHECKS = (
    "replay",
    "pendulum_checks",
    "horizons",
    "osc_fixed",
    "osc_switch",
    "burgers_fit",
    "period_fit",
    "encoding",
    "autonomous",
    "comparison",
)
PARENTS = {
    "autonomous": ("encoding",),
    "osc_score": ("osc_fixed", "osc_switch", "holdout"),
    "burgers_score": ("burgers_fit", "holdout", "fine_grid"),
    "burgers_grid": ("burgers_fit", "holdout", "burgers_score"),
    "period_score": ("period_fit",),
}


def experiment(name):
    return importlib.import_module("experiments." + MODULES.get(name, name))


def configuration(name, smoke=False):
    cfg = settings(name)
    return dict(cfg, stage=name, smoke=smoke)


def process(task):
    directory, i, case, cfg = task
    out = directory / f"{i:03d}"
    out.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = time.perf_counter()
    name = cfg["stage"]
    print(f"{name} {i:03d} START {case}", flush=True)
    try:
        record = experiment(name).run(out, case, cfg)
        record.update(
            seconds=time.perf_counter() - begin, peak_mib=peak_mib(), case=case
        )
        json_write(out / "metrics.json", record)
        print(f"{name} {i:03d} DONE {record['seconds']:.1f} s", flush=True)
        return i, True
    except Exception:
        message = traceback.format_exc()
        (out / "failure.txt").write_text(message)
        print(f"{name} {i:03d} ERROR {message}", file=sys.stderr, flush=True)
        return i, False


def run_stage(directory, cfg, cases, workers):
    name = cfg["stage"]
    directory.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    files = [Path(__file__).resolve()]
    for group in ("baselines", "sanode", "experiments", "configs"):
        files.extend(
            p for p in (ROOT / group).rglob("*") if p.suffix in (".json", ".py")
        )
    workers = min(len(cases), workers)
    json_write(
        directory / "manifest.json",
        dict(
            environment=environment(),
            config=cfg,
            cases=cases,
            workers=workers,
            source={str(p.relative_to(ROOT)): digest(p) for p in files},
        ),
    )
    job = experiment(name)
    if hasattr(job, "prepare"):
        job.prepare(directory, cfg)
    tasks = [(directory, i, case, cfg) for i, case in enumerate(cases)]
    # Separate cases have independent seeds and share no trained parameters.
    if workers == 1:
        failed = [i for i, ok in map(process, tasks) if not ok]
    else:
        ctx = mp.get_context("fork" if sys.platform == "linux" else "spawn")
        with ctx.Pool(workers, maxtasksperchild=1) as pool:
            failed = [i for i, ok in pool.imap_unordered(process, tasks) if not ok]
    files = {
        str(p.relative_to(directory)): digest(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }
    json_write(directory / "completion.json", dict(failed=sorted(failed), files=files))
    print(f"{name}: {len(cases) - len(failed)}/{len(cases)} complete", flush=True)
    if failed:
        raise SystemExit(f"Failed {name} cases: {sorted(failed)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("all", *STAGES))
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT / "results",
        help="parent directory of the experiment outputs",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="parallel CPU processes (default 1)"
    )
    parser.add_argument(
        "--list", action="store_true", help="show stages or cases without writing files"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="exercise the training routines with reduced budgets under ROOT/smoke",
    )
    args = parser.parse_args()
    if args.stage is None and not (args.list or args.smoke):
        parser.error("Choose a stage, --list or --smoke.")
    if args.workers < 1:
        parser.error("--workers must be positive")
    stages = CHECKS if args.smoke else STAGES
    root = args.root.expanduser().resolve()
    if args.smoke:
        root = root / "smoke"
    if args.stage not in ("all", None):
        if args.stage not in stages:
            parser.error("This stage needs full-size training outputs.")
        stages = (args.stage,)
    if not args.list:
        for name in stages:
            if (root / name).exists():
                parser.error(f"{root / name} already exists. Choose a fresh --root.")
            for parent in PARENTS.get(name, ()):
                if (
                    parent not in stages
                    and not (root / parent / "completion.json").is_file()
                ):
                    parser.error(f"Run {parent} under {root} before {name}.")
    for name in stages:
        cfg = configuration(name, args.smoke)
        cases = list(experiment(name).cases(cfg))
        if args.list:
            print(f"{name:<16} {len(cases):>3} cases", *PARENTS.get(name, ()))
            if args.stage == name:
                for i, case in enumerate(cases):
                    print(f"  {i:03d} {case}")
            continue
        run_stage(root / name, cfg, cases, args.workers)


if __name__ == "__main__":
    main()
