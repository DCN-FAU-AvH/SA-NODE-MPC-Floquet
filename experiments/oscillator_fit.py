"""Oscillator training on common, global and adaptive intervals.

Use the same short transition initialization and post-update selection for
global and windowed fields. No test points or vector-field labels are used.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from sanode.clock_field import ClockField
from sanode.fields import n_parameters
from sanode.fit_tools import fingerprint, measure, save_model, trajectory
from sanode.io import csv_write, json_write
from sanode.monitored_fit import fit_segment, safe_prefix
from sanode.odes import initial_grid, reference


def cases(c):
    seeds = c["seeds"][:1] if c["smoke"] else c["seeds"]
    if c["group"] == "adaptive":
        for s in seeds:
            yield dict(name="pendulum", steps=600, model="sa", design="nested", seed=s)
        for name in ("duffing", "pendulum"):
            for s in seeds:
                for m in ("sa", "time"):
                    yield dict(
                        name=name,
                        steps=c["systems"][name]["steps"],
                        model=m,
                        design="adaptive",
                        seed=s,
                    )
    else:
        for mode in ("common", "global"):
            for name in ("duffing", "pendulum"):
                for m in ["sa", "time"] if mode == "common" else ["sa", "time", "auto"]:
                    for s in seeds:
                        yield dict(
                            name=name,
                            steps=c["systems"][name]["steps"],
                            model=m,
                            design=mode,
                            seed=s,
                        )
        for s in seeds:
            yield dict(
                name="pendulum", steps=100, model="auto", design="adaptive", seed=s
            )


def sampling(c, name):
    r = c["systems"][name]["radius"]
    grid = initial_grid(r)
    count = 32 if c["smoke"] else c["n_train"]
    ns = 8 if c["smoke"] else c["n_valid"]

    def draw(split, n):
        return np.random.default_rng(
            c[split + "_seed"] + int(name == "duffing")
        ).uniform(-r, r, (n, 2))

    train = np.concatenate([grid, draw("train", count - len(grid))])
    valid = draw("valid", ns)
    if len(np.unique(np.vstack((train, valid)), axis=0)) != count + ns:
        raise ArithmeticError("Overlapping samples")
    return train, valid


def prepare(out, c):
    meta = {}
    for name in c["systems"]:
        train, valid = sampling(c, name)
        n = max(case["steps"] for case in cases(c) if case["name"] == name)
        if c["smoke"]:
            n = 10
        x = np.concatenate([train, valid])
        y = reference(name, x, n, c["dt"])
        np.save(out / (name + ".npy"), y)
        meta[name] = dict(
            train=fingerprint(train),
            valid=fingerprint(valid),
            steps=n,
            training_n=len(train),
        )
    json_write(out / "data.json", meta)


def initialize(net, train, valid, c, case, start, out):
    """Fit one-step transitions at sampled times, then use full rollouts.

    The time support and the state samples come entirely from the training
    window. This uses exactly the same observations as the rollout loss.
    """
    dt = c["dt"]
    steps, n = len(train) - 1, len(train[0])
    generator = torch.Generator().manual_seed(
        c["batch_seed"] * 2 + 100000 * case["seed"] + start
    )
    opt = torch.optim.Adam(net.parameters(), lr=c["warm_lr"])
    last = 2 if c["smoke"] else c["warm_steps"]
    rows = []
    clipped = 0
    seconds = monitor = 0.0
    begin = perf_counter()
    for i in range(1, last + 1):
        if i > 1 and (i - 1) % c["warm_lr_step"] == 0:
            opt.param_groups[0]["lr"] *= c["warm_decay"]
        seq = torch.randint(n * steps, (c["warm_batch"],), generator=generator)
        j = seq // n
        a = seq % n
        p = train[j, a]
        times = dt * j.to(train.dtype)
        target = train[j + 1, a]
        opt.zero_grad(set_to_none=True)
        forecast = trajectory(net, p, dt, 1, c["solver"], start=times)[0]
        loss = ((forecast - target) / dt).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(i)
        loss.backward()
        grad = float(
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), c["clip"], error_if_nonfinite=True
            )
        )
        clipped += int(grad > c["clip"])
        opt.step()
        if i % 500 and i != last:
            continue
        seconds += perf_counter() - begin
        begin = perf_counter()
        tr, tp = measure(net, train, dt, c["solver"])
        va, vp = measure(net, valid, dt, c["solver"])
        rows.append(
            dict(
                step=i,
                train_rms=tr,
                train_max=tp,
                valid_rms=va,
                valid_max=vp,
                grad_pre=grad,
                lr=opt.param_groups[0]["lr"],
                clipped=clipped,
            )
        )
        monitor += perf_counter() - begin
        begin = perf_counter()
    csv_write(out / "initialization.csv", rows)
    save_model(out / "initialization.npz", net)
    return dict(
        init_seconds=seconds,
        init_monitor_seconds=monitor,
        init_nfe=4 * last,
        init_updates=last,
    )


def run(out, case, c):
    name = case["name"]
    settings = c["systems"][name]
    mode = case["design"]
    steps = 10 if c["smoke"] else case["steps"]
    nt = 32 if c["smoke"] else c["n_train"]
    a = torch.tensor(
        np.load(out.parent / (name + ".npy"), mmap_mode="r")[: steps + 1],
        dtype=torch.float32,
    )
    train, valid = a[:, :nt], a[:, nt:]
    count = 1 if mode == "global" else settings["common_count"]
    cuts = np.rint(np.linspace(0, steps, count + 1)).astype(int)
    span = settings["fit_steps"]
    if mode == "global":
        span = steps
    if mode == "common":
        span = steps / count
    # Keep one clock scale under warm transfer, also on a short terminal fit.
    net = ClockField(case["model"], c["width"], case["seed"], span * c["dt"])
    start = 0
    rows = []
    while start < steps:
        end = (
            int(cuts[len(rows) + 1])
            if mode in ("global", "common")
            else min(start + span, steps)
        )
        segment = slice(start, end + 1)
        folder = out / f"window_{len(rows):02d}"
        tmp = out / f"start_{len(rows):02d}"
        tmp.mkdir()
        stats = initialize(net, train[segment], valid[segment], c, case, start, tmp)
        row = fit_segment(folder, net, train[segment], valid[segment], case, c, start)
        for f in tmp.iterdir():
            f.rename(folder / f.name)
        tmp.rmdir()
        row.update(stats, scale=net.scale)
        ts = perf_counter()
        if mode in ("adaptive", "nested"):
            row.update(
                safe_prefix(net, train[start:], c["dt"], c["solver"], c["epsilon"])
            )
        else:
            row.update(span=end - start, accepted_peak=row["train_max"], scan_steps=0)
        row.update(stop=start + row["span"], search_seconds=perf_counter() - ts)
        rows.append(row)
        csv_write(out / "windows.csv", rows)
        print(
            out.name,
            name,
            case["seed"],
            mode,
            case["model"],
            start,
            row["stop"],
            "peak",
            row["accepted_peak"],
            flush=True,
        )
        if not row["span"]:
            break
        start = row["stop"]
        if c["smoke"] and len(rows) >= 2:
            break
    return dict(
        complete=start == steps,
        covered_steps=start,
        windows=len(rows),
        params_per_window=n_parameters(net),
        params=n_parameters(net) * len(rows),
        train_nfe=sum(r["train_nfe"] + r["init_nfe"] for r in rows),
        fit_seconds=sum(r["fit_seconds"] + r["init_seconds"] for r in rows),
        monitor_seconds=sum(
            r["monitor_seconds"] + r["init_monitor_seconds"] for r in rows
        ),
        search_seconds=sum(r["search_seconds"] for r in rows),
    )
