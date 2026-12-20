# Long-Time Trajectory Approximation via SA-NODEs

Numerical experiments for Ziqian Li and Nikolaos M. Matzakos,
*Long-Time Trajectory Approximation via SA-NODEs: Model Predictive and Floquet Strategies*.

This source distribution generates the initial conditions, numerical reference solutions,
trained fields and evaluation data for Section 5. It contains no pretrained weights
or precomputed results. To build the tables and figures, run the experiments first.

The [original release](https://github.com/DCN-FAU-AvH/SA-NODE-MPC-Floquet/tree/54f0889f9a73e2c08102e16734d7a333dd860bb8)
preserves the earlier training scripts and their original configurations.

## Getting started

Use Python 3.12 on Linux or macOS. Run all commands from this directory.
The solvers and training routines run on the CPU.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py --list
python run.py --smoke
```

The smoke test uses small training budgets under `results/smoke/`. It checks the
training routines and output formats. Use full runs for scientific comparisons.

## Running the experiments

To run the entire study in dependency order and then generate the paper outputs, use

```sh
python run.py all --workers 4
python -m analysis.paper
```

Full training is computationally intensive. The three oscillator and Burgers
training stages alone took about 65 CPU-hours in total on the original hardware.
Each worker runs one case at a time with a single CPU thread. The default is one
worker. Choose a worker count within your CPU and memory allocation.

To run just the Burgers study in a separate output directory, use

```sh
python run.py burgers_fit --root ../burgers_run --workers 4
python run.py holdout --root ../burgers_run --workers 2
python run.py fine_grid --root ../burgers_run --workers 4
python run.py burgers_score --root ../burgers_run --workers 4
python run.py burgers_grid --root ../burgers_run --workers 4
```

Use `python run.py STAGE --list` to inspect the individual cases. All stages in
one study must use the same `--root` (default `results/`). Existing stage directories
are protected against overwriting. Choose a new root to repeat a study. For a full
study under a custom root, pass the same `--root` to `python -m analysis.paper`.

## Section 5

| Section | Experiment | Stages in run order | Main outputs |
| --- | --- | --- | --- |
| 5.2 | Pendulum and forced Duffing | `replay`, `osc_fixed`, `osc_switch`, `holdout`, `osc_score` | Fig. 5.1 and Table 5.1 |
| 5.3 | Sparse and noisy observations | Same oscillator runs | Table 5.2 |
| 5.3 | Independent horizon fits, width and tolerance | `horizons`, `pendulum_checks` | Table 5.3 and sensitivity checks |
| 5.4 | Forced viscous Burgers equation | `burgers_fit`, `holdout`, `fine_grid`, `burgers_score`, `burgers_grid` | Fig. 5.2 and Table 5.4 |
| 5.5 | Clock encodings, launch phase and autonomous models | `encoding`, `autonomous` | Table 5.5 and supporting comparisons |
| 5.5 | Paired van der Pol refits | `period_fit`, `period_score` | Fig. 5.3 and Table 5.6 |
| 5.6 | Eight-period deployment comparison | `comparison` | Table 5.7 |

Run `holdout` once per output root. It supplies independent reference trajectories
to both oscillator and Burgers evaluations. The original grid and clock models
are trained by `replay` and `encoding`. The autonomous transfer experiment reads
the periodic weights produced by `encoding`.

Each full stage writes the case order and settings to `manifest.json` and stores
the numerical outputs in numbered directories. `completion.json` lists any
failures and records file checksums. Inspect the case metrics, score files and
trajectories in these directories. The analysis command reads completed stages
and writes seven LaTeX tables, three PDF figures with PNG previews, and
`paired_intervals.csv` to `results/paper/`. Use `--out` to change this destination.

## Numerical conventions

- Window peaks include the prediction immediately before each reset. Free and
  reset deployments use the same fitted fields. Test trajectories are excluded
  from training and checkpoint selection.
- The Burgers solver evolves real Fourier coefficients by a dealiased
  Fourier–Galerkin discretization. The training output step is 0.1. The table
  and space–time figure use four RK4 substeps per output interval, giving 0.025.
  The physical reference uses 256 real coefficients and is checked against 512.
- The periodic training penalty uses a divergence integral. Stability is assessed
  separately from the eigenvalues of the monodromy matrix.

The revision calculations used CPU workers on FAU TinyFat with Python 3.9.23,
NumPy 1.26.4, SciPy 1.13.1, PyTorch 2.8.0 and torchdiffeq 0.2.5.
The local environment in [requirements.txt](requirements.txt) uses Python 3.12 and
Matplotlib 3.11.2 for figure export. Floating-point differences can affect the
trained fields and adaptive cuts. The Burgers timing column measures the local
run and depends on the hardware.

## Source layout

- [configs/](configs/) contains the grids, seeds, training budgets and evaluation settings.
- [experiments/](experiments/) contains the stage implementations used by [run.py](run.py).
- [sanode/](sanode/) contains the fields, reference solvers, optimizers and diagnostics.
- [baselines/](baselines/) contains the original window and periodic training routines.
- [analysis/](analysis/) contains the table and figure generators.
- [tests/](tests/) contains numerical tests for the solvers, training and deployment.

The code is distributed under the [MIT license](LICENSE).
