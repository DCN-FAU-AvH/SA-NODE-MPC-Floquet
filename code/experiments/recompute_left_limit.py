"""Recompute every archived MPC composite under the left-limit convention.

Why this exists.  ``MPCSANODE.trajectory_data_ic`` is the deployed composite:
at an interior switch time the next window has already reset to the data, so
the stored value there is exact and the error is zero.  The supremum of the
composite error over ``[0,T]`` is therefore NOT the maximum of that array.  On
``I_k = [tau_k, tau_{k+1})`` the governing window is ``k`` and the supremum is
the left limit at ``tau_{k+1}``, which the reset overwrites -- and that is
exactly where the sawtooth peaks.

The paper reports ``max_k eps_k^win``.  This script makes every derived
artifact agree with it: error series, trajectories, results.json.  Nothing is
retrained; the archived per-window checkpoints are replayed.

Uncovered horizons.  When the window cap binds, the composite does not exist
on the final stretch.  The old pipeline left zeros there and the error series
then reported ``|truth|``, a number with no meaning as a prediction error.
Here those samples are written as NaN and the sup is taken over the covered
part only, with the uncovered interval recorded separately.

Usage:  python3 experiments/recompute_left_limit.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from mpc.window_sanode import WindowSANODE  # noqa: E402

RESULTS = CODE_ROOT / "results" / os.environ.get("STAGE", "full")

# (directory, hidden_dim, activation) for every archived composite
TARGETS = [
    ("P1_pendulum", 128, "relu"),
    ("P4_duffing", 128, "relu"),
    *[(f"P2_NvsT/T{T}", 128, "relu") for T in (5, 10, 15, 20)],
    *[(f"P3_eps_sweep/eps{e}", 128, "relu")
      for e in ("1.0", "0.7", "0.5", "0.35", "0.25")],
]


def composite_left_limit(ckpts, t, u_true, hidden_dim, act):
    """Replay the windows, keeping the left limit at interior switch times.

    Returns (u_pred, covered_mask).  Samples outside every window are NaN.
    """
    d = u_true.shape[2]
    out = np.full_like(u_true, np.nan)
    covered = np.zeros(len(t), dtype=bool)
    out[0] = u_true[0]
    covered[0] = True
    blobs = []
    for p in ckpts:
        b = torch.load(p, map_location="cpu", weights_only=True)
        blobs.append((float(b["t_start"]), float(b["t_end"]), b["state_dict"]))
    blobs.sort(key=lambda z: z[0])

    for k, (t0, t1, sd) in enumerate(blobs):
        idx = np.nonzero((t >= t0 - 1e-6) & (t <= t1 + 1e-6))[0]
        if len(idx) < 2:
            continue
        model = WindowSANODE(device=torch.device("cpu"), data_dim=d,
                             hidden_dim=hidden_dim, t_start=t0, t_end=t1,
                             time_steps=len(idx), non_linearity=act)
        model.load_state_dict(sd)
        model.eval()
        with torch.no_grad():
            traj = model.trajectory_global(
                torch.tensor(u_true[idx[0]], dtype=torch.float32),
                torch.tensor(t[idx], dtype=torch.float32),
                include_initial=True,
            ).numpy()
        # Window k owns [tau_k, tau_{k+1}] closed.  Its right-endpoint value
        # is the LEFT LIMIT, which is where the sawtooth peaks.  Window k+1
        # must therefore not overwrite that index with its own data reset, so
        # every window after the first skips its left endpoint.
        write = idx if k == 0 else idx[1:]
        src = traj if k == 0 else traj[1:]
        out[write] = src
        covered[write] = True
    return out, covered


def main() -> None:
    summary = []
    for rel, hid, act in TARGETS:
        d = RESULTS / rel
        ck = sorted((d / "checkpoints").glob("window_*.pt"))
        if not ck or not (d / "trajectories.npz").exists():
            print(f"[skip] {rel}")
            continue
        z = dict(np.load(d / "trajectories.npz"))
        t, u_true = z["t"], z["u_true"]
        u_new, covered = composite_left_limit(ck, t, u_true, hid, act)

        err = np.linalg.norm(u_new - u_true, axis=2).max(axis=1)
        sup = float(np.nanmax(err))
        old = float(np.linalg.norm(z["u_pred"] - u_true, axis=2).max(axis=1).max())
        n_unc = int((~covered).sum())

        z["u_pred"] = u_new
        np.savez(d / "trajectories.npz", **z)
        # rewrite the PRIMARY error series in place, so every figure and
        # table reads the left-limit convention; uncovered samples are blank
        es = d / "err_series.csv"
        if es.exists():
            with es.open() as fh:
                rows_es = list(csv.DictReader(fh))
            if len(rows_es) == len(t) and "mpc_err" in rows_es[0]:
                for i, r in enumerate(rows_es):
                    r["mpc_err"] = ("" if np.isnan(err[i])
                                    else f"{err[i]:.10g}")
                with es.open("w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows_es[0].keys()))
                    w.writeheader()
                    w.writerows(rows_es)
        with (d / "err_series_left_limit.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "mpc_err_left_limit", "covered"])
            for i in range(len(t)):
                w.writerow([f"{t[i]:.10g}",
                            "" if np.isnan(err[i]) else f"{err[i]:.10g}",
                            int(covered[i])])
        rj = d / "results.json"
        if rj.exists():
            r = json.loads(rj.read_text())
            r["mpc_err_Linfty"] = sup            # primary field, left-limit
            r["mpc_err_Linfty_left_limit"] = sup  # kept as an alias
            r["n_uncovered_samples"] = n_unc
            if n_unc:
                r["uncovered_from_t"] = float(t[~covered][0])
            rj.write_text(json.dumps(r, indent=2))
        summary.append((rel, old, sup, n_unc))
        print(f"{rel:26s} old={old:.4f}  left-limit={sup:.4f}  uncovered={n_unc}")

    (RESULTS / "left_limit_summary.json").write_text(json.dumps(
        [{"run": a, "old_sup": b, "left_limit_sup": c, "uncovered": d_}
         for a, b, c, d_ in summary], indent=2))

    # keep the sweep AGGREGATES (results.json + CSV) in the same convention,
    # so a clean pipeline reproduces what the paper reports
    def _ll(exp):
        f = RESULTS / exp / "err_series_left_limit.csv"
        if not f.exists():
            return None, None
        rows_ = list(csv.DictReader(f.open()))
        v = [float(r["mpc_err_left_limit"]) for r in rows_
             if r["mpc_err_left_limit"] != ""]
        unc = [float(r["t"]) for r in rows_ if r["covered"] == "0"]
        return (max(v) if v else None), (min(unc) if unc else None)

    for name, sub, key in [("P2_NvsT", "N_vs_T.csv", "T"),
                           ("P3_eps_sweep", "N_vs_eps.csv", "eps")]:
        rj_ = RESULTS / name / "results.json"
        if not rj_.exists():
            continue
        d_agg = json.loads(rj_.read_text())
        for row in d_agg.get("rows", []):
            v_ = float(row[key])
            sub_dir = (f"{name}/T{int(v_)}" if key == "T"
                       else f"{name}/eps{v_:g}" if (RESULTS / f"{name}/eps{v_:g}").exists()
                       else f"{name}/eps{v_}")
            sup, unc = _ll(sub_dir)
            if sup is not None:
                row["mpc_err_Linfty"] = sup
                if key == "eps":
                    row["uncovered_from_t"] = unc
        rj_.write_text(json.dumps(d_agg, indent=2))
        fcsv = RESULTS / name / sub
        if fcsv.exists():
            rows_ = list(csv.DictReader(fcsv.open()))
            m = {f"{float(r[key]):g}": r for r in d_agg["rows"]}
            for r in rows_:
                r["mpc_err_Linfty"] = f"{m[f'{float(r[key]):g}']['mpc_err_Linfty']:.6g}"
            with fcsv.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows_[0].keys()))
                w.writeheader()
                w.writerows(rows_)
    print("sweep aggregates unified")


if __name__ == "__main__":
    main()
