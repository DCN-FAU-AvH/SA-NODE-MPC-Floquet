# Long-Time Trajectory Approximation via SA-NODEs

**SA-NODE-LT** implements two training strategies that keep semi-autonomous neural ODEs (SA-NODEs) accurate over long time horizons, where a single network trained once on $[0,T]$ carries an error certificate that deteriorates double exponentially in $T$. Both strategies avoid this barrier by resetting the state: the **model predictive** strategy partitions the horizon adaptively and restarts every window from observed data, and the **Floquet** strategy trains a time-periodic model whose learned Poincaré return map is driven toward contraction and then runs with no data at deployment. This repository provides a PyTorch implementation of both strategies together with the scripts that generate every figure and table of the paper.

The source code is for the paper: Z. Li, N. M. Matzakos. *Long-Time Trajectory Approximation via SA-NODEs: Model Predictive and Floquet Strategies*, 2026.

## Installation

To get started, clone this repository and install the required dependencies. We recommend using a virtual environment. The required packages are written in the `requirements.txt` file. All experiments run on CPU.

## Usage

The whole pipeline is driven by one script, `./run_all.sh smoke` for a quick validation pass and `./run_all.sh full` for the paper-scale runs. Each experiment can also be run alone with its own configuration file, for instance `python experiments/run_P4_duffing.py --config configs/full/P4.yaml`. Results are written to `results/`, the figures to `figs/`, and every number quoted in the paper is emitted as a LaTeX macro into `generated/numbers.tex`.

**(1) The model predictive strategy**

```math
\text{forced Duffing:}\quad \dot x_1 = x_2,\quad \dot x_2 = x_1 - x_1^3 + 0.1\cos(\pi t);
\qquad
\text{pendulum:}\quad \dot x_1 = x_2,\quad \dot x_2 = -\sin x_1 .
```

- **Composite approximation of a forced Duffing equation:**
  Run `run_P4_duffing.py` to train the composite model of Algorithm 3.1 against the monolithic baselines under a matched number of gradient steps (Section 5.2).

- **Window count, tolerance, and the exponential barrier:**
  Run `run_P1_pendulum.py`, `run_P2_NvsT.py` and `run_P3_eps_sweep.py` to exhibit the error growth of the monolithic baselines and to measure how the window count grows with the horizon and with the tolerance (Section 5.3).

- **Deployment without data resets:**
  Run `run_P5_predicted_ic.py` to chain the archived windows from their own predictions instead of the true state, which is the predicted-IC deployment of Proposition 3.7.

- **Width budget:**
  Run `run_W0_width.py` to sweep the width on a single fixed window and compare the realized decay with the $P^{-1/2}$ rate of Theorem 2.1.

**(2) The Floquet strategy**

```math
\text{Stuart--Landau:}\quad \dot r = r\,(0.1 - r^2),\quad \dot\theta = 1;
\qquad
\text{van der Pol:}\quad \dot x_1 = x_2,\quad \dot x_2 = \mu\,(1-x_1^2)\,x_2 - x_1,\quad \mu = 0.5 .
```

- **Certification ablation:**
  Run `run_F1_certification.py` to train the two-by-two ablation over the time encoding and the Floquet loss, and to score every model by the spectral radius of its one-period stroboscopic monodromy (Section 5.4).

- **Orbital hypotheses and the launch phase:**
  Run `run_F4_orbital.py` to measure, on the archived checkpoints, the two hypotheses of Theorem 4.22 and the effect of shifting the launch phase.

- **Oscillation of the learned field:**
  Run `run_F3_oscillation.py` to measure the $C^1$ oscillation $\eta$ that decides whether the reduction of Lemma 4.15 applies, and to compare the divergence surrogate with the full monodromy spectrum.

- **Autonomous training, cold and warm started:**
  Run `run_F0_autonomous.py` for the negative result, where training without the time encoding relaxes to an equilibrium on every seed, and `run_F5_warmstart.py` for the repair, which fine-tunes from the converged encoded weights and evaluates the certification chain of Corollary 4.18.

- **Comparison of the two strategies:**
  Run `run_C1_head2head.py` to place both strategies on the van der Pol oscillator over eight periods under one protocol (Section 5.5).

## Citation

If you use this project in your research, please cite us using the following BibTeX entry:

```bibtex
@article{LiMatzakos26,
  title  = {Long-Time Trajectory Approximation via {SA-NODE}s: Model Predictive and {F}loquet Strategies},
  author = {Li, Ziqian and Matzakos, Nikolaos M.},
  year   = {2026}
}
```
