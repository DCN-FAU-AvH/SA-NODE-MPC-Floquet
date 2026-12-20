"""Physical-space comparisons for the first new Burgers start and training seed.

At an interior cut the stored value is the
left prediction. The reset is used only to start the next window.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .figures import GRAY, INK, RED, export, pick
from .records import file_hash, load, read, require

DIMS = (8, 16, 32)
TP = 2 * np.pi
NX = 1024
TICKS = np.linspace(0, TP, 5)
LABELS = ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]
DASHES = (0, (4.4, 2.4))


def spatial(a, x):
    """Synthesize the real series without using the solver's FFT code."""
    kx = np.arange(1, a.shape[-1] // 2 + 1)[:, None] * x
    phi = np.sqrt(2) * np.stack((np.cos(kx), np.sin(kx)), axis=1).reshape(-1, len(x))
    return a @ phi


def rms(a):
    """No repeated periodic endpoint in the spatial quadrature."""
    return np.sqrt(np.mean(a**2, axis=-1))


def reconstruct(a, x):
    """Check all plotted samples, including the normalization of every Fourier pair."""
    u = spatial(a, x)
    np.testing.assert_allclose(
        rms(u), np.linalg.norm(a, axis=-1), rtol=2e-13, atol=1e-14
    )
    np.testing.assert_allclose(u.mean(-1), 0.0, atol=2e-14)
    return u


def coefficients(root, ic=0, seed=42):
    """Recover matching trajectories by their case metadata, never by rank."""
    folders = ("holdout", "burgers_score", "burgers_grid")
    meta = {g: load(root / g / "manifest.json") for g in folders}
    records = {g: load(root / g / "completion.json") for g in folders}

    def checked(g, key):
        p = root / g / key
        require(not records[g]["failed"], f"Incomplete stage {g}")
        require(file_hash(p) == records[g]["files"][key], f"Changed input {p}")
        return p

    for g in folders:
        checked(g, "manifest.json")
    cfg = meta["holdout"]["config"]
    other = meta["burgers_grid"]["config"]
    require(
        cfg["high_d"] == other["high_d"] == 256
        and cfg["dt"] == other["step"] == 0.1
        and cfg["burgers_steps"] == 100
        and other["d"] == 32
        and other["mode"] == "data"
        and other["split"] == "blind",
        "Incompatible reference or diagnostic",
    )
    require(
        0 <= ic < cfg["burgers_n"] and ic in other["indices"], "Unavailable test start"
    )
    fields = {}
    for d in (256, *DIMS):
        k = meta["holdout"]["cases"].index(dict(task="burgers", d=d))
        f = checked("holdout", f"{k:03d}/truth.npy")
        fields[d] = np.load(f, mmap_mode="r", allow_pickle=False)[:, ic].copy()
        require(fields[d].shape == (101, d), "Reference shape")
    high = fields.pop(256)
    trials = meta["burgers_score"]["cases"]
    coarse = {}
    for d in DIMS:
        (sel,) = pick(trials, d=d, design="common", model="sa", seed=seed)
        j = trials.index(sel)
        path = checked("burgers_score", f"{j:03d}/trajectories.npz")
        with np.load(path, allow_pickle=False) as data:
            cuts = data["cuts"]
            np.testing.assert_array_equal(cuts, np.arange(0, 101, 20))
            coarse[d] = data["data"][:, ic].copy()
        np.testing.assert_array_equal(fields[d][0], high[0, :d])
        np.testing.assert_array_equal(coarse[d][0], fields[d][0])
        (score,) = pick(
            read(checked("burgers_score", f"{j:03d}/per_ic.csv")), ic=ic, mode="data"
        )
        delta = np.pad(coarse[d], ((0, 0), (0, 256 - d))) - high
        np.testing.assert_allclose(
            np.linalg.norm(delta) / np.sqrt(len(high)), score["total_rms"], rtol=1e-12
        )

    k = meta["burgers_grid"]["cases"].index(dict(ic=ic, seed=seed))
    with np.load(
        checked("burgers_grid", f"{k:03d}/paths.npz"), allow_pickle=False
    ) as data:
        np.testing.assert_allclose(coarse[32], data["rk4_1"], rtol=0.0, atol=1e-10)
        refined = data["rk4_4"]
    np.testing.assert_array_equal(refined[0], fields[32][0])
    windows = pick(
        read(checked("burgers_grid", f"{k:03d}/windows.csv")), solver="rk4_4"
    )
    require(len(windows) == 5, "Incorrect number of windows")
    for row, left, right in zip(windows, cuts[:-1], cuts[1:]):
        require((row["start"], row["stop"]) == (left, right), "Inconsistent cut")
    return high, refined, fields, coarse, windows


def physical_pair(high, refined, window_sse):
    """Check all plotted samples, including the prediction just before a reset."""
    x = TP * np.arange(NX) / NX
    t = np.linspace(0, 10, len(high))
    u = reconstruct(high, x)
    z = reconstruct(refined, x)
    require(len(window_sse) == 5, "Expected five intervals")
    for start, expected in zip(range(0, 100, 20), window_sse):
        e = (z - u)[start + 1 : start + 21]
        np.testing.assert_allclose(np.sum(rms(e) ** 2), expected, rtol=1e-11)
    return x, t, u, z


def periodic(q):
    """The repeated sample at 2 pi is used for display only."""
    return np.concatenate([q, q[..., :1]], axis=-1)


def xaxis(ax):
    ax.set_xticks(TICKS, LABELS)
    ax.set_xlim(0, TP)
    ax.tick_params(labelsize=8.5, length=3)
    ax.grid(False)


def curves(ax, x, u, z):
    xp = np.append(x, TP)
    ax.plot(xp, periodic(u), color=INK, lw=1.95, label="Fine reference")
    ax.plot(xp, periodic(z), ls=DASHES, color=RED, lw=1.5, label="SA-NODE")
    xaxis(ax)


def spacetime(x, t, u, z, folder):
    """Use a single field normalization and an independent absolute-error scale."""
    fig = plt.figure(figsize=(8.55, 5.85))
    cols = fig.add_gridspec(
        1, 3, left=0.069, right=0.979, bottom=0.553, top=0.934, wspace=0.21
    )
    bar = fig.add_gridspec(
        1, 3, left=0.069, right=0.979, bottom=0.476, top=0.492, wspace=0.21
    )
    line = fig.add_gridspec(
        1, 3, left=0.069, right=0.979, bottom=0.119, top=0.339, wspace=0.21
    )
    err = np.abs(z - u)
    mag = max(1.4, np.ceil(5 * max(abs(u).max(), abs(z).max())) / 5)
    top = max(0.20, np.ceil(20 * err.max()) / 20)
    dx, dt = x[1], t[1]
    ecmap = LinearSegmentedColormap.from_list(
        "error", ["#fffaf0", "#f7bf68", "#e46430", "#a42943", "#441344"], 256
    )
    titles = ["(a)  Fine reference", "(b)  SA-NODE,  $d=32$", "(c)  Absolute error"]
    for i, (q, title) in enumerate(zip((u, z, err), titles)):
        a = fig.add_subplot(cols[i])
        a.grid(False)
        m = a.imshow(
            periodic(q),
            origin="lower",
            aspect="auto",
            interpolation="none",
            extent=(-dx / 2, TP + dx / 2, -dt / 2, t[-1] + dt / 2),
            cmap=ecmap if i == 2 else "RdBu_r",
            vmin=0 if i == 2 else -mag,
            vmax=top if i == 2 else mag,
        )
        a.set_xticks(TICKS, LABELS)
        a.set_yticks(np.arange(0, 11, 2))
        a.set(xlim=(0, TP), ylim=(0, t[-1]))
        a.tick_params(labelsize=8.5, length=3)
        a.set_title(title, loc="left", pad=6)
        a.spines[["top", "right"]].set_visible(True)
        a.spines[:].set_linewidth(0.5)
        if i == 0:
            a.set_ylabel("Time, $t$")
        if i == 1 or i == 2:
            cax = fig.add_subplot(bar[:2] if i == 1 else bar[2])
            cax.grid(False)
            levels = np.linspace(-mag, mag, 5) if i == 1 else np.linspace(0, top, 5)
            cb = fig.colorbar(m, cax=cax, orientation="horizontal", ticks=levels)
            cb.outline.set_linewidth(0.45)
            cb.ax.tick_params(labelsize=8.25, length=2.5, pad=2)
            cb.set_label(
                r"Field $u(x,t)$"
                if i == 1
                else r"$|u_{\mathrm{SA}}-u_{\mathrm{ref}}|$",
                fontsize=9,
                labelpad=1.2,
            )
    for i, (j, label) in enumerate(
        [(20, r"(d)  $t=2^{-}$"), (50, "(e)  $t=5$"), (100, "(f)  $t=10$")]
    ):
        a = fig.add_subplot(line[i])
        curves(a, x, u[j], z[j])
        a.set_title(label, loc="left", pad=6)
        a.set_title(
            f"RMS   {rms(err[j]):.4f}",
            loc="right",
            fontsize=8.25,
            color=GRAY,
            weight="normal",
            pad=6,
        )
        lo, hi = (-0.57, 0.65) if i else (-1.25, 1.4)
        if i:
            a.set_yticks([-0.5, 0, 0.5])
        a.set_ylim(
            min(lo, 1.05 * min(u[j].min(), z[j].min())),
            max(hi, 1.05 * max(u[j].max(), z[j].max())),
        )
        if i == 0:
            a.set_ylabel("$u(x,t)$")
        a.set_xlabel("Position, $x$", labelpad=1.2)
    fig.legend(
        handles=a.get_legend_handles_labels()[0],
        labels=["Fine reference ($d=256$)", "SA-NODE ($d=32$, $h=0.025$)"],
        loc="lower center",
        ncol=2,
        fontsize=9,
        handlelength=3.0,
        bbox_to_anchor=(0.5, -0.003),
    )
    export(fig, folder, "C_spacetime")
