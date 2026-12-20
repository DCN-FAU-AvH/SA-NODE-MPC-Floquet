"""Score immutable weights. Only the scoring layer has access to a complete test curve."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from sanode.clock_field import ClockField
from sanode.double_flow import Exported, advance, predict
from sanode.fields import field
from sanode.fit_tools import measure, restore, trajectory
from sanode.galerkin import distance
from sanode.io import csv_read, csv_write, digest, json_write, settings
from sanode.odes import energy
from sanode.windows import summary

from . import burgers_fit, oscillator_fit


def cases(c):
    if c["smoke"]:
        raise ValueError("This scoring stage requires complete frozen checkpoints")
    for group in c["parents"]:
        src = burgers_fit if group == "burgers_fit" else oscillator_fit
        for i, case in enumerate(src.cases(dict(settings(group), smoke=False))):
            yield dict(group=group, index=i, **case)


def stored(folder):
    """Staged data may not have changed after the parent run completed."""
    obj = json.loads((folder / "completion.json").read_text())
    if obj["failed"]:
        raise ArithmeticError(f"Unfinished run {folder}")
    for p, h in obj["files"].items():
        if digest(folder / p) != h:
            raise ArithmeticError(p)
    return digest(folder / "completion.json")


def prepare(directory, c):
    root = directory.parent
    meta = {g: stored(root / g) for g in c["parents"] + [c["test"]]}
    if "burgers_fit" in c["parents"]:
        meta["fine_grid"] = stored(root / "fine_grid")
    for parent in c["parents"]:
        obj = json.loads((root / parent / "manifest.json").read_text())
        if obj["config"] != dict(settings(parent), stage=parent, smoke=False):
            raise ArithmeticError(f"Training configuration changed {parent}")
    json_write(directory / "parent_checksums.json", meta)


def load_np(p):
    return np.load(p, mmap_mode="r", allow_pickle=False)


def reference(root, case, c, cfg):
    """Pair each fit with the independent reference of the same dimension."""
    folder = root / case["group"]
    parent = root / c["test"]
    trials = json.loads((parent / "manifest.json").read_text())["cases"]

    def fetch(expected):
        return parent / f"{trials.index(expected):03d}"

    if case["group"] == "burgers_fit":
        d = case["d"]
        train = load_np(folder / f"train_{d}.npy")
        valid = load_np(folder / f"valid_{d}.npy")
        high = settings(c["test"])["high_d"]
        fine = load_np(fetch(dict(task="burgers", d=high)) / "truth.npy")
        y = load_np(fetch(dict(task="burgers", d=d)) / "truth.npy")
        np.testing.assert_array_equal(y[0], fine[0, :, :d])
    else:
        n = cfg["n_train"]
        name = case["name"]
        y_train = load_np(folder / (name + ".npy"))[: case["steps"] + 1]
        train, valid = y_train[:, :n], y_train[:, n:]
        path = fetch(dict(task="oscillator", name=name))
        y = load_np(path / "truth.npy")[: len(train)]
        fine = None
    return train, valid, y, fine


def network(case, cfg, row):
    if "d" in case:
        return field(case["model"], case["d"], cfg["width"], case["seed"])
    return ClockField(case["model"], cfg["width"], case["seed"], float(row["scale"]))


def export(folder, label, scale):
    with np.load(folder / (label + ".npz")) as w:
        return Exported(w, scale)


def load_models(src, case, cfg, rows, label):
    return [
        export(src / f"window_{i:02d}", label, float(r.get("scale", 1.0)))
        for i, r in enumerate(rows)
    ]


def train_replay(src, case, cfg, rows, train, valid):
    """Recreate all monitored checkpoint scores, including the accepted interval."""
    results = []
    for j, row in enumerate(rows):
        p = src / f"window_{j:02d}"
        curve = csv_read(p / "curve.csv")
        best = min(curve, key=lambda z: float(z["valid_rms"]))
        if int(best["step"]) != int(row["selected"]):
            raise ArithmeticError("Wrong validation minimum")
        net = restore(p / "best.npz", network(case, cfg, row))
        a = int(row["start"])
        b = a + int(row["fit_steps"]) + 1
        delta = {}
        for name, x in [("train", train), ("valid", valid)]:
            data = torch.tensor(x[a:b], dtype=torch.float32)
            rms, peak = measure(net, data, cfg["dt"], cfg["solver"])
            for k, val in [(name + "_rms", rms), (name + "_max", peak)]:
                delta[k + "_delta"] = abs(val - float(row[k]))
        results.append(dict(window=j, selected=int(best["step"]), **delta))
    return results


@torch.no_grad()
def replay(src, case, cfg, rows, truth, cuts, absolute, targets, fine=None):
    """Second implementation, with PyTorch layers rather than NumPy evaluation."""
    models = [
        restore(src / f"window_{i:02d}/best.npz", network(case, cfg, r)).double()
        for i, r in enumerate(rows)
    ]
    x = torch.tensor(truth[:1], dtype=torch.float64)
    results = {}
    for mode in ("data", "free", "projected"):
        if mode not in targets:
            continue
        parts = [x]
        for j, (left, r) in enumerate(zip(cuts[:-1], cuts[1:])):
            u = (
                parts[-1][-1]
                if mode == "free"
                else torch.tensor(truth[left], dtype=torch.float64)
            )
            if mode == "projected" and left:
                u = torch.tensor(fine[left, :, : truth.shape[-1]], dtype=torch.float64)
            model = models[0 if absolute else j]
            parts.append(
                trajectory(
                    model,
                    u,
                    cfg["dt"],
                    r - left,
                    "rk4",
                    start=left * cfg["dt"] if absolute else 0.0,
                )
            )
        y = torch.cat(parts).numpy()
        scale = np.maximum(1.0, np.linalg.norm(targets[mode], axis=-1))
        results[mode + "_delta"] = float(
            np.max(np.linalg.norm(y - targets[mode], axis=-1) / scale)
        )
    return results


def error_rows(y, truth, cuts, obs, epsilon, fine=None):
    """Use two-sided noisy errors for peaks and left states for integrated errors."""
    e = np.linalg.norm(y - truth, axis=-1)
    left = e.copy()
    for i, x in obs.items():
        e[i] = np.maximum(e[i], np.linalg.norm(x - truth[i], axis=-1))
    peak = e.max(axis=0)
    row = summary(peak, e[-1], epsilon)
    row.update(
        rms=np.sqrt(np.mean(left**2)),
        prefix_peak=left[: cuts[1] + 1].max(),
        pass_count=np.sum(peak <= epsilon),
        n_obs=len(obs),
        scalars=len(obs) * truth.shape[-1],
        largest_gap=max(np.diff([0, *sorted(obs), cuts[-1]])),
    )
    post = cuts[1] + 1
    if post < len(y):
        row.update(
            post_median=np.median(e[post:].max(axis=0)),
            post_rms=np.mean(left[post:] ** 2) ** 0.5,
        )
    per_ic = dict(peak=peak, terminal=e[-1], rms=np.mean(left**2, axis=0) ** 0.5)
    if post < len(y):
        per_ic["post"] = e[post:].max(axis=0)
    if fine is not None:
        d = truth.shape[-1]
        total = distance(y, fine)
        trunc = distance(truth, fine)
        den = np.sqrt(np.mean(np.sum(fine * fine, axis=-1)))
        cross = np.mean(np.sum((y - truth) * (truth - fine[..., :d]), axis=-1))
        np.testing.assert_allclose(
            np.mean(total**2),
            np.mean(left**2) + np.mean(trunc**2) + 2 * cross,
            atol=1e-12,
            rtol=1e-10,
        )
        if np.max(total - left - trunc) > 1e-9:
            raise ArithmeticError("Triangle inequality")
        relative = np.sqrt(np.mean(total**2)) / den
        row.update(
            total_rms=np.mean(total**2) ** 0.5,
            total_relative=relative,
            truncation_rms=np.mean(trunc**2) ** 0.5,
            rom_relative=row["rms"] / den,
            tail_rms=np.mean(np.sum(fine[..., d:] ** 2, axis=-1)) ** 0.5,
            twice_cross=2 * cross,
            total_max=total.max(),
            reference_rms=den,
            energy_mae=0.5
            * np.mean(abs(np.sum(y * y, axis=-1) - np.sum(fine * fine, axis=-1))),
        )
        row.update(
            observed_span_rms=np.mean(total[: cuts[-2] + 1] ** 2) ** 0.5,
            last_window_rms=np.mean(total[cuts[-2] + 1 :] ** 2) ** 0.5,
        )
        per_ic.update(
            total_rms=np.mean(total**2, axis=0) ** 0.5,
            total_peak=total.max(axis=0),
            total_end=total[-1],
            ref_rms=np.mean(np.sum(fine * fine, axis=-1), axis=0) ** 0.5,
        )
    return row, per_ic, e


def observed(truth, cuts, stride=1, amplitude=0.0, seed=0):
    """Construct an explicit and minimal set of observations for predict()."""
    if not stride:
        return {}
    rng = np.random.default_rng(seed)
    data = {}
    for j, i in enumerate(cuts[1:-1], 1):
        if j % stride:
            continue
        obs = truth[i].copy()
        if amplitude:
            v = rng.normal(size=obs.shape)
            obs += amplitude * v / np.linalg.norm(v, axis=-1)[:, None]
        data[i] = obs
    return data


def expand(rows):
    if not rows:
        return [0]
    starts = [int(r["start"]) for r in rows]
    stops = [int(r["stop"]) for r in rows]
    if starts != [0] + stops[:-1] or min(np.subtract(stops, starts)) <= 0:
        raise ValueError("Noncontiguous windows")
    return [0] + stops


def adaptive_cuts(root, case):
    candidates = json.loads((root / "osc_switch/manifest.json").read_text())["cases"]
    i = candidates.index(
        dict(
            model="sa",
            design="adaptive",
            seed=case["seed"],
            name=case["name"],
            steps=case["steps"],
        )
    )
    p = root / "osc_switch" / f"{i:03d}"
    if not json.loads((p / "metrics.json").read_text())["complete"]:
        return None
    return expand(csv_read(p / "windows.csv"))


def horizon_rows(e, rows, cuts, cfg, split):
    """Count every fitted field needed by each physical prefix. No regression fit."""
    results = []
    for t in cfg["horizons"]:
        n = round(t / cfg["dt"])
        if n > cuts[-1]:
            results.append(
                dict(
                    split=split,
                    horizon=t,
                    covered=False,
                    coverage_time=cuts[-1] * cfg["dt"],
                )
            )
            continue
        k = int(np.searchsorted(cuts, n))
        used = rows[:k]
        x = e[: n + 1]
        peak = x.max(axis=0)
        results.append(
            dict(
                split=split,
                horizon=t,
                windows=k,
                params=k * 10 * cfg["width"],
                observations=k - 1,
                ratio=k / t,
                covered=True,
                coverage_time=t,
                latest_fit=(int(used[-1]["start"]) + int(used[-1]["fit_steps"]))
                * cfg["dt"],
                latest_scan=(int(used[-1]["start"]) + int(used[-1]["scan_steps"]))
                * cfg["dt"],
                scan_beyond_T=max(
                    0,
                    (int(used[-1]["start"]) + int(used[-1]["scan_steps"]) - n)
                    * cfg["dt"],
                ),
                fit_beyond_T=max(
                    0,
                    (int(used[-1]["start"]) + int(used[-1]["fit_steps"]) - n)
                    * cfg["dt"],
                ),
                train_seconds=sum(
                    float(r["init_seconds"]) + float(r["fit_seconds"]) for r in used
                ),
                train_nfe=sum(int(r["train_nfe"]) + int(r["init_nfe"]) for r in used),
                occupied=np.mean(peak <= cfg["epsilon"]),
                rms=np.mean(x**2) ** 0.5,
                maximum=x.max(),
                median=np.median(peak),
                p95=np.quantile(peak, 0.95),
            )
        )
    return results


def run(out, case, c):
    root = out.parent.parent
    source = root / case["group"] / f"{case['index']:03d}"
    cfg = settings(case["group"])
    stats = json.loads((source / "metrics.json").read_text())
    if stats["case"] != {k: v for k, v in case.items() if k not in ("group", "index")}:
        raise ArithmeticError("Case pairing")
    rows = csv_read(source / "windows.csv")
    if not stats["complete"]:
        json_write(
            out / "failure_accounting.json", dict(stats=stats, last_attempt=rows[-1])
        )
        rows = [r for r in rows if int(r["span"]) > 0]
        if not rows:
            return dict(complete=False, covered_steps=0)
    train, valid, test, fine = reference(root, case, c, cfg)
    eps = cfg["epsilon"]
    dt = cfg["dt"]
    global_field = case["design"] == "global"
    nested = case["design"] == "nested"
    is_pde = "d" in case
    is_pendulum = case.get("name") == "pendulum"
    cuts = expand(rows)
    if not stats["complete"]:
        n = cuts[-1] + 1
        # The last fit can use labels past the covered prefix. Preserve these
        # only for checking the fit, never for a test deployment.
        full_train, full_valid = train, valid
        train, valid, test = train[:n], valid[:n], test[:n]
        if is_pde:
            fine = fine[:n]
    else:
        full_train, full_valid = train, valid
    if cuts[-1] != len(test) - 1:
        raise ArithmeticError("Incompatible time axes")
    if global_field:
        n = cfg["systems"][case["name"]]["common_count"]
        cuts = np.rint(np.linspace(0, len(test) - 1, n + 1)).astype(int).tolist()
    loader = load_models(source, case, cfg, rows, "best")
    repeat = train_replay(source, case, cfg, rows, full_train, full_valid)
    csv_write(out / "train_replay.csv", repeat)
    train_delta = max(v for r in repeat for k, v in r.items() if k.endswith("_delta"))
    scores = []
    samples = []
    local = []
    prefixes = []
    meshes = []
    regions = []
    predictions = {}
    tracks = {}

    def evaluate(
        split,
        mode,
        y,
        truth,
        obs,
        exact,
        partition,
        seconds,
        sub=1,
        selector="best",
        draw=0,
    ):
        desc = dict(split=split, mode=mode, substeps=sub, selector=selector, draw=draw)
        bad = (~np.isfinite(y)) | (
            np.abs(y) > np.sqrt(np.finfo(float).max / (8 * y.size))
        )
        if np.any(bad):
            index = np.argwhere(bad)[0]
            scores.append(
                dict(
                    **desc,
                    status="numerical_failure",
                    first_bad_step=int(index[0]),
                    first_bad_ic=int(index[1]),
                    n_obs=len(obs),
                    intervention=bool(obs),
                    full_coverage=bool(stats["complete"]),
                    deploy_seconds=seconds,
                )
            )
            return None
        desc["status"] = "ok"
        line, ic, e = error_rows(y, truth, partition, obs, eps, exact)
        line["largest_gap"] *= dt
        line["intervention"] = bool(obs)
        line["full_coverage"] = bool(stats["complete"])
        if mode == "projected":
            # Use only internal snapshots. The reference for the error decomposition
            # remains the closed Galerkin solution, including in this diagnostic.
            if obs:
                diff = np.stack([x - truth[i] for i, x in obs.items()])
                line["snapshot_gap_rms"] = np.sqrt(np.mean(np.sum(diff**2, axis=-1)))
                line["snapshot_gap_max"] = np.linalg.norm(diff, axis=-1).max()
            else:
                line["snapshot_gap_rms"] = line["snapshot_gap_max"] = None
        scores.append(
            dict(
                **desc,
                **line,
                deploy_seconds=seconds,
                deploy_nfe=4 * sub * (len(truth) - 1),
            )
        )
        if (
            sub == 1
            and selector == "best"
            and draw == 0
            and mode in ("data", "free", "projected")
        ):
            if split == "blind":
                predictions[mode] = y
                for i in range(truth.shape[1]):
                    samples.append(
                        dict(mode=mode, ic=i, **{k: v[i] for k, v in ic.items()})
                    )
            if split == "train" and not is_pde:
                line25 = summary(e[:, :25].max(0), e[-1, :25], eps)
                regions.append(dict(**desc, region="original_grid", **line25))
            if split == "blind" and is_pendulum:
                for region, mask in [
                    ("rotation", energy(truth[0]) > 2),
                    ("libration", energy(truth[0]) < 2),
                ]:
                    if mask.any():
                        regions.append(
                            dict(
                                **desc,
                                region=region,
                                **summary(e[:, mask].max(0), e[-1, mask], eps),
                            )
                        )
            if nested and mode == "data":
                prefixes.extend(horizon_rows(e, rows, cuts, cfg, split))
            mass = np.sum(e[1:] ** 2)
            for i, (left, r) in enumerate(zip(partition[:-1], partition[1:])):
                b = e[left + 1 : r + 1]
                local.append(
                    dict(
                        split=split,
                        mode=mode,
                        window=i,
                        start=left,
                        stop=r,
                        peak=b.max(),
                        rms=np.mean(b**2) ** 0.5,
                        endpoint=b[-1].max(),
                        fraction=np.sum(b**2) / max(mass, 1e-30),
                    )
                )
        return line

    def replay_mode(mode, truth, partition, stride=1, sub=1, amp=0.0, draw=0, net=None):
        if mode == "projected":
            if not is_pde or truth is not test:
                raise ValueError("Projection check requires the new Burgers ensemble")
            obs = observed(fine[..., : truth.shape[-1]], partition)
        else:
            obs = observed(truth, partition, stride, amp, c.get("noise_seed", 0) + draw)
        begin = perf_counter()
        y = predict(
            loader if net is None else net,
            partition,
            truth[0],
            obs,
            dt,
            sub,
            absolute=global_field,
        )
        return y, obs, perf_counter() - begin

    # Training and validation grid errors of the deployed chain, including overshoots past H.
    for split, data in [("train", train), ("validation", valid)]:
        y, obs, sec = replay_mode("data", data, cuts)
        evaluate(split, "data", y, data, obs, None, cuts, sec)
        free, empty, elapsed = replay_mode("free", data, cuts, 0)
        evaluate(split, "free", free, data, empty, None, cuts, elapsed)

    # Re-enter the excluded sample with the old field to audit minimality in
    # float64. Do not silently move a cut when step refinement changes a sign.
    if case["design"] in ("adaptive", "nested"):
        first_crossings = []
        for sub in c["substeps"]:
            y, obs, sec = replay_mode("data", train, cuts, sub=sub)
            if sub > 1:
                evaluate("train", "data", y, train, obs, None, cuts, sec, sub)
                if nested:
                    prefixes.extend(
                        horizon_rows(
                            np.linalg.norm(y - train, axis=-1),
                            rows,
                            cuts,
                            cfg,
                            f"train_h{sub}",
                        )
                    )
            for j, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                e = np.linalg.norm(y[a + 1 : b + 1] - train[a + 1 : b + 1], axis=-1)
                excluded = None
                if b + 1 < len(full_train):
                    old_field = advance(loader[j], y[b], (b - a) * dt, dt, 1, sub)[0]
                    excluded = np.linalg.norm(
                        old_field - full_train[b + 1], axis=-1
                    ).max()
                first_crossings.append(
                    dict(
                        window=j,
                        substeps=sub,
                        accepted_peak=e.max(),
                        excluded=excluded,
                        valid=e.max() <= eps,
                        minimal=None if excluded is None else excluded > eps,
                    )
                )
        csv_write(out / "switch_checks.csv", first_crossings)
    split, data, exact = "blind", test, fine
    modes = [("data", 1), ("free", 0)]
    if is_pde:
        modes.append(("projected", 1))
    for mode, stride in modes:
        previous = previous_score = None
        for sub in c["substeps"]:
            y, obs, sec = replay_mode(mode, data, cuts, stride, sub)
            metrics = evaluate(split, mode, y, data, obs, exact, cuts, sec, sub)
            if metrics is None:
                previous = previous_score = None
                continue
            if sub == 1:
                tracks[mode] = y
            if previous is not None:
                delta = np.linalg.norm(y - previous, axis=-1)
                key = "total_relative" if is_pde else "median"
                meshes.append(
                    dict(
                        mode=mode,
                        substeps=sub,
                        change_max=delta.max(),
                        change_rms=np.mean(delta**2) ** 0.5,
                        endpoint_change=abs(metrics[key] - previous_score[key]),
                        pass_rate_change=metrics["pass_rate"]
                        - previous_score["pass_rate"],
                    )
                )
            previous, previous_score = y, metrics
    if "data" in tracks:
        for other in ("free", "projected"):
            if other in tracks:
                np.testing.assert_array_equal(
                    tracks["data"][: cuts[1] + 1], tracks[other][: cuts[1] + 1]
                )
    # These are frozen-cut sensitivities. The incoming training weights were selected independently.
    for label in [
        "step_2000",
        f"step_{cfg['updates']}",
    ]:  # latest weight is saved even if never selected
        other = load_models(source, case, cfg, rows, label)
        y, obs, sec = replay_mode("data", test, cuts, net=other)
        evaluate("blind", "data", y, test, obs, fine, cuts, sec, selector=label)
    if global_field:
        other_cuts = adaptive_cuts(root, case)
        if other_cuts is not None:
            for sub in c["substeps"]:
                y, obs, sec = replay_mode("data_adaptive", test, other_cuts, sub=sub)
                evaluate(
                    "blind", "data_adaptive", y, test, obs, None, other_cuts, sec, sub
                )
    if case["design"] == "adaptive" and is_pendulum and case["model"] == "sa":
        amp = c["noise"] * float(np.sqrt(np.mean(np.sum(train * train, axis=-1))))
        for sub in c["substeps"]:
            y, obs, sec = replay_mode("sparse", test, cuts, 2, sub)
            evaluate("blind", "sparse", y, test, obs, None, cuts, sec, sub)
            for j in range(1, c["repeats"] + 1):
                y, obs, sec = replay_mode("noise", test, cuts, sub=sub, amp=amp, draw=j)
                evaluate("blind", "noise", y, test, obs, None, cuts, sec, sub, draw=j)
                scores[-1]["noise_bound"] = amp if obs else 0.0
    check = replay(source, case, cfg, rows, test, cuts, global_field, tracks, fine)
    csv_write(out / "scores.csv", scores)
    if samples:
        csv_write(out / "per_ic.csv", samples)
    if local:
        csv_write(out / "per_window.csv", local)
    if meshes:
        csv_write(out / "mesh.csv", meshes)
    if regions:
        csv_write(out / "regions.csv", regions)
    if prefixes:
        csv_write(out / "prefixes.csv", prefixes)
    np.savez_compressed(
        out / "trajectories.npz",
        cuts=np.asarray(cuts),
        **predictions,
    )
    return dict(
        complete=stats["complete"],
        covered_steps=cuts[-1],
        train_replay_max=train_delta,
        **check,
        replay_alert=bool(
            len(check) != (3 if is_pde else 2)
            or max([train_delta, *check.values()]) > c["rtol_check"]
        ),
        deployment_failures=sum(s["status"] != "ok" for s in scores),
        scores=len(scores),
    )
