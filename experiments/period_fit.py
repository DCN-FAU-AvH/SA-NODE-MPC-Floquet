"""Clock-biased paired trials. Model selection sees only a single physical period.

We retain the 1,500-update checkpoint for comparison. Validation
uses prescribed, nearby initial values distinct from both the orbit and the
deployment trajectory. No spectral or long-horizon quantity selects a weight.
"""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from baselines.floquet.periodic_sanode import PeriodicSANODE
from sanode.fit_tools import fingerprint, save_model
from sanode.io import ROOT, csv_write, json_write
from sanode.periodic import cycle, ivp
from sanode.refit import divergence_proxy, pack, phase, relax, state_digest, trajectory


def config():
    return json.loads((ROOT / "configs/clock.json").read_text())


def cases(c):
    settings = config()
    for seed in settings["refit_seeds"]:
        for shift in settings["refit_percent"]:
            yield dict(seed=seed, percent=shift)
            if c["smoke"]:
                return


def prepare(directory, c):
    d = config()
    rhs, t, p = cycle("van_der_pol")
    v = np.asarray(rhs(0, p))
    normal = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    grid = np.linspace(0, t, d["train_steps"] + 1)
    offsets = [0.0, -c["validate_offset"], c["validate_offset"]]
    if len(set(offsets + [d["ic_offset"]])) != 4:
        raise ValueError("Overlapping train/validation/test")
    y = np.stack([ivp(rhs, p + s * normal, t, grid) for s in offsets])
    np.savez_compressed(directory / "selection.npz", y=y, grid=grid, offsets=offsets)
    json_write(directory / "training_config.json", d)


class Observer:
    """One loss arm of a synchronized pair. Pre-update diagnostics are labelled."""

    def __init__(self, out, case, condition, y, t, c):
        self.out = out / condition
        self.out.mkdir()
        self.c = c
        self.d = config()
        opt = self.d["optimization"]
        self.opt = opt
        self.t = t
        self.period = t * (1 + case["percent"] / 100)
        self.y = y
        self.n = len(y[0]) - 1
        self.b = condition == "B"
        torch.manual_seed(case["seed"])
        self.net = PeriodicSANODE(
            device=torch.device("cpu"),
            hidden_dim=64,
            T_hat=self.period,
            time_steps_per_period=self.n + 1,
            encoding="periodic",
        )
        self.initial = state_digest(self.net.state_dict())
        self.adam = torch.optim.Adam(self.net.parameters(), lr=opt["lr"])
        self.phi = phase(torch.linspace(0, t, 2 * self.n + 1), self.period)
        self.div_phi = phase(
            torch.linspace(0, self.period, 2 * self.n + 1), self.period
        )
        self.steps = 0
        self.detached = None
        self.fallback = False
        self.history = []
        self.rows = []
        self.best = {"valid": float("inf"), "train": float("inf")}
        self.best_at = {}
        self.blocks = []
        self.opt_time = self.monitor_time = 0.0

    def update(self):
        opt = self.opt
        i = self.steps
        if i and i % opt["lr_step"] == 0:
            self.adam.param_groups[0]["lr"] *= opt["lr_gamma"]
        self.adam.zero_grad(set_to_none=True)
        weights = pack(self.net)
        a, _, _, w = weights
        fit = trajectory(weights, self.y[0, 0], self.phi, self.t / self.n)
        mse = (fit - self.y[0]).square().mean()
        regularizer = (a.norm(dim=(0, 2)) * w.norm(dim=0)).sum()
        base = opt["weight"] * mse + opt["barron"] * regularizer
        proxy = base.new_tensor(0.0)
        extra = base.new_tensor(0.0)
        if self.b:
            if i % self.d["refresh"] == 0:
                curve, self.fallback = relax(
                    weights, self.y[0, 0], self.div_phi, self.period / self.n
                )
                if curve is not None:
                    self.detached = curve
                if self.detached is None:
                    raise FloatingPointError("No usable auxiliary path")
            proxy = divergence_proxy(
                weights, self.detached, self.div_phi[::2], self.period / self.n
            )
            extra = opt["penalty"] * (proxy - opt["threshold"]).relu().square()
        loss = base + extra
        if not torch.isfinite(loss):
            raise FloatingPointError(i)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), 1.0, error_if_nonfinite=True
        )
        self.history.append(
            [float(x.detach()) for x in (mse, regularizer, proxy, extra)]
            + [int(self.fallback), float(grad), self.adam.param_groups[0]["lr"]]
        )
        self.adam.step()
        self.steps += 1

    @torch.no_grad()
    def observe(self):
        weights = pack(self.net)
        errors = torch.stack(
            [trajectory(weights, y[0], self.phi, self.t / self.n) - y for y in self.y]
        )
        if not torch.isfinite(errors).all():
            raise FloatingPointError(self.steps)
        sq = errors[:, 1:].double().square().sum(-1)
        tr = float(sq[0].mean().sqrt())
        va = float(sq[1:].mean().sqrt())
        for name, val in [("train", tr), ("valid", va)]:
            if val < self.best[name]:
                self.best[name] = val
                self.best_at[name] = self.steps
                save_model(self.out / (name + ".npz"), self.net)
        self.rows.append(
            dict(
                step=self.steps,
                train_rms=tr,
                valid_rms=va,
                negative_rms=float(sq[1].mean().sqrt()),
                positive_rms=float(sq[2].mean().sqrt()),
                fit_mse=float(errors[0].square().mean()),
                lr=self.adam.param_groups[0]["lr"],
                best_train=self.best["train"],
                best_valid=self.best["valid"],
                best_train_step=self.best_at["train"],
                best_valid_step=self.best_at["valid"],
            )
        )
        if self.steps in self.c["save_steps"]:
            save_model(self.out / f"step_{self.steps}.npz", self.net)

    def advance(self, block):
        begin = perf_counter()
        for i in range(block):
            self.update()
            if self.steps % self.c["check"] == 0 or i == block - 1:
                self.opt_time += perf_counter() - begin
                begin = perf_counter()
                self.observe()
                self.monitor_time += perf_counter() - begin
                begin = perf_counter()
        self.blocks.append(self.best.copy())
        csv_write(self.out / "curve.csv", self.rows)
        save_model(self.out / "last.npz", self.net)

    def plateau(self, key):
        h = self.blocks
        return len(h) >= 3 and all(
            (a[key] - b[key]) / max(a[key], 1e-12) < self.c["tolerance"]
            for a, b in zip(h[-3:-1], h[-2:])
        )

    def close(self):
        h = np.array(self.history)
        np.savez_compressed(
            self.out / "pre_update.npz",
            **dict(
                zip(
                    [
                        "mse",
                        "barron",
                        "proxy",
                        "penalty",
                        "fallback",
                        "grad_norm",
                        "lr",
                    ],
                    h.T,
                )
            ),
        )
        active = h[:, 3] > 0
        stats = dict(
            initial=self.initial,
            fit_seconds=self.opt_time,
            monitor_seconds=self.monitor_time,
            steps=self.steps,
            chosen=self.best_at["valid"],
            best_fit_at=self.best_at["train"],
            valid_plateau=self.plateau("valid"),
            train_plateau=self.plateau("train"),
            active_steps=int(active.sum()),
            active_fallback=int(np.sum(active & (h[:, 4] > 0))),
            last_active=int(np.flatnonzero(active)[-1] + 1) if active.any() else 0,
            fallback_steps=int(h[:, 4].sum()),
        )
        json_write(self.out / "record.json", stats)
        return stats


def run(out, case, c):
    with np.load(out.parent / "selection.npz") as data:
        y = torch.tensor(data["y"], dtype=torch.float32)
        t = float(data["grid"][-1])
    arms = [Observer(out, case, cond, y, t, c) for cond in ("A", "B")]
    if arms[0].initial != arms[1].initial:
        raise ArithmeticError("Unpaired initialization")
    for _ in range(1 if c["smoke"] else c["cap"] // c["block"]):
        for arm in arms:
            arm.advance(4 if c["smoke"] else c["block"])
        print(out.name, case, arms[0].steps, [a.best for a in arms], flush=True)
        if arms[0].steps >= c["earliest"] and all(
            a.plateau(k) for a in arms for k in ("train", "valid")
        ):
            break
    return dict(
        train_sha=fingerprint(y[0]),
        validation_sha=fingerprint(y[1:]),
        a=arms[0].close(),
        b=arms[1].close(),
    )
