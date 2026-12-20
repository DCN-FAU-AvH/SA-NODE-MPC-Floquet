"""Independent, double-precision evaluation of planar periodically driven fields.

Three separate operations are involved: solve for a fixed point of the map over
the *model* period, integrate the coupled state and variational system there,
and measure time-synchronous errors on an unaltered *physical* grid.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from baselines.systems import stuart_landau, van_der_pol


def ivp(f, x, period, times=None, tol=2e-12):
    result = solve_ivp(
        f, (0.0, period), x, t_eval=times, method="DOP853", rtol=tol, atol=tol * 1e-2
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return result.y.T


def cycle(name):
    if name == "stuart_landau":
        return stuart_landau(), 2 * np.pi, np.array([np.sqrt(0.1), 0.0])
    if name != "van_der_pol":
        raise ValueError(name)
    rhs = van_der_pol(0.5)

    def residual(z):
        initial = np.array([0.0, z[1]])
        return ivp(rhs, initial, z[0])[-1] - initial

    result = root(residual, [6.38, 2.04], tol=1e-11)
    t, v = result.x
    if np.linalg.norm(result.fun) > 1e-10 or not (6 < t < 7 and 1.8 < v < 2.5):
        raise ArithmeticError("No nondegenerate target orbit")
    return rhs, t, np.array([0.0, v])


def prepare(directory, c, smoke, refits=False):
    m = 3 if smoke else max(c["original_periods"], c["frozen_periods"])
    for name in ["van_der_pol"] if refits else ["stuart_landau", "van_der_pol"]:
        rhs, t, p = cycle(name)
        v = np.asarray(rhs(0, p))
        x0 = p + c["ic_offset"] * np.array([-v[1], v[0]]) / np.linalg.norm(v)
        cycle_path = ivp(rhs, p, t, np.linspace(0, t, c["orbit_steps"] + 1))
        supervised = ivp(rhs, p, t, np.linspace(0, t, c["train_steps"] + 1))
        times = np.linspace(0, m * t, m * c["eval_steps"] + 1)
        truth = ivp(rhs, x0, m * t, times)
        if np.linalg.norm(cycle_path[-1] - p) > 1e-9:
            raise ArithmeticError("Target return mismatch")
        np.savez_compressed(
            directory / f"{name}.npz",
            period=t,
            base=p,
            x0=x0,
            cycle=cycle_path,
            training=supervised,
            truth=truth,
        )


class Drive:
    def __init__(self, state, encoding, period):
        def read(pattern):
            return np.stack(
                [np.asarray(state[pattern.format(i)], dtype=float) for i in [1, 2]]
            )

        self.space = read("fc1_time_{}.weight")
        self.clock = read("b_time_{}.weight")
        self.bias = read("b_time_{}.bias")
        self.readout = read("fc3_time_{}.weight")[:, 0]
        self.period = period
        self.encoding = encoding
        if encoding not in ("linear", "periodic"):
            raise ValueError(encoding)

    def inputs(self, t):
        """Raw time on [0,P] for a linear arm, unwrapped physical time otherwise."""
        t = np.asarray(t)
        if self.encoding == "linear":
            return self.bias + t[..., None, None] * self.clock[:, :, 0]
        angle = t * (2 * np.pi / self.period)
        return (
            self.bias
            + np.sin(angle)[..., None, None] * self.clock[:, :, 0]
            + np.cos(angle)[..., None, None] * self.clock[:, :, 1]
        )

    def field(self, x, b):
        return np.sum(self.readout * np.tanh(self.space @ x + b), axis=1)

    def rhs(self, t, x):
        return self.field(x, self.inputs(t))

    def augmented(self, t, y):
        a = np.tanh(self.space @ y[:2] + self.inputs(t))
        f = np.sum(self.readout * a, axis=1)
        jac = np.einsum("ij,ijk->ik", self.readout * (1 - a * a), self.space)
        return np.r_[f, (jac @ y[2:6].reshape(2, 2)).ravel(), np.trace(jac)]

    def variational(self, x, points=None, tol=2e-12):
        ts = None if points is None else np.linspace(0, self.period, points + 1)
        y = ivp(self.augmented, np.r_[x, 1.0, 0.0, 0.0, 1.0, 0.0], self.period, ts, tol)
        return y[:, :2], y[-1, 2:6].reshape(2, 2), y[-1, 6]

    def lock(self, p, points):
        """Seek the fixed point near the relaxed target anchor, not an arbitrary minimum."""
        z = p.copy()
        for _ in range(8):
            z = ivp(self.rhs, z, self.period, tol=2e-10)[-1]
            if np.linalg.norm(z) > 50:
                z = p.copy()
                break

        def residual(x):
            path, m, _ = self.variational(x, tol=4e-12)
            return path[-1] - x, m - np.eye(2)

        r0 = float(np.linalg.norm(residual(z)[0]))
        found = root(residual, z, jac=True, tol=1.0e-10)
        point = found.x
        y, M, log_det = self.variational(point, points)
        closure = float(np.linalg.norm(y[-1] - point))
        span = float(np.linalg.norm(np.ptp(y, axis=0)))
        out = dict(
            relaxed_residual=r0,
            closure=closure,
            relative_closure=closure / max(1.0, span),
            span=span,
            root_x=float(point[0]),
            root_y=float(point[1]),
            closed=False,
            stable=False,
        )
        if out["relative_closure"] > 1.0e-8 or span < 1.0e-6 or np.max(np.abs(y)) > 50:
            out["status"] = "unresolved"
            return out, None
        coarse, M2, _ = self.variational(point, points, tol=2e-8)
        lam = np.linalg.eigvals(M)
        rho = float(max(abs(lam)))
        out.update(
            closed=True,
            rho=rho,
            det=float(np.linalg.det(M)),
            stable=bool(rho < 1),
            status="stable" if rho < 1 else "unstable",
            spectral_gap_to_one=1 - rho,
            mu1_re=float(lam[0].real),
            mu1_im=float(lam[0].imag),
            mu2_re=float(lam[1].real),
            mu2_im=float(lam[1].imag),
            div_exp=float(np.exp(log_det)),
            det_residual=abs(np.linalg.det(M) - np.exp(log_det)),
            rho_refinement=abs(rho - max(abs(np.linalg.eigvals(M2)))),
            orbit_refinement=float(np.max(np.linalg.norm(coarse - y, axis=-1))),
        )
        return out, y

    def rollout(self, x0, true_period, n, steps):
        """Classical RK4 at fixed physical times. Stop on escape instead of padding."""
        h = true_period / steps
        y = np.empty((n * steps + 1, 2))
        y[0] = x = x0.copy()
        offsets = np.linspace(0.0, true_period, 2 * steps + 1)
        f = self.field
        for k in range(n):
            start = k * true_period if self.encoding == "periodic" else 0.0
            b = self.inputs(start + offsets)
            for i in range(steps):
                k1 = f(x, b[2 * i])
                k2 = f(x + 0.5 * h * k1, b[2 * i + 1])
                k3 = f(x + 0.5 * h * k2, b[2 * i + 1])
                k4 = f(x + h * k3, b[2 * i + 2])
                x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
                j = k * steps + i + 1
                y[j] = x
                if not np.isfinite(x).all():
                    return y[:j], True
                if x @ x > 50**2:
                    return y[: j + 1], True
        return y, False


def directed(points, polygon):
    """Vertex-to-polyline distance, including the closing edge."""
    start = polygon[:-1]
    d = polygon[1:] - start
    denom = np.maximum(np.sum(d * d, axis=1), 1.0e-25)
    largest = 0.0
    for i in range(0, len(points), 32):
        v = points[i : i + 32, None, :] - start
        weight = np.clip(np.sum(v * d, axis=2) / denom, 0.0, 1.0)
        delta = v - weight[..., None] * d
        largest = max(largest, float(np.max(np.min(np.sum(delta**2, axis=2), axis=1))))
    return np.sqrt(largest)


def orbit_distance(a, b):
    return max(directed(a, b), directed(b, a))


def evaluate(state, case, ref, c, smoke):
    t = float(ref["period"])
    period = t * (1 + case["percent"] / 100)
    model = Drive(state, case["encoding"], period)
    n = 3 if smoke else c["frozen_periods"]
    if case["source"] == "nominal" and case["percent"] == 0:
        n = 3 if smoke else c["original_periods"]
    m = c["eval_steps"]
    if case["encoding"] == "linear" and period != t:
        raise ValueError("Linear controls must reset their clock every true period")
    metrics, orb = model.lock(ref["base"], c["orbit_steps"])
    radius = 0.30 if case["system"] == "stuart_landau" else 0.05
    out = dict(**case, **metrics, physical_period=t, model_period=period, n_periods=n)
    if orb is not None:
        gamma = ref["cycle"]
        geom = orbit_distance(orb, gamma)
        out.update(
            geometry=geom,
            geometry_change=abs(geom - orbit_distance(orb[::2], gamma[::2])),
            det_pass=bool(metrics["det"] <= radius),
            rho_pass=bool(metrics["rho"] <= radius),
        )
    y, escaped = model.rollout(ref["x0"], t, n, m)
    err = np.linalg.norm(y - ref["truth"][: len(y)], axis=1)
    elapsed = (len(y) - 1) / m
    out.update(
        escaped=escaped,
        observed_periods=elapsed,
        prefix_peak=float(err.max()),
        peak=None if escaped else float(err.max()),
        end=None if escaped else float(err[-1]),
    )
    # Polar angle is a diagnostic of winding, not an isochron coordinate.
    sign = 1 if case["system"] == "stuart_landau" else -1

    def phase(a):
        return np.unwrap(np.arctan2(sign * a[:, 1], a[:, 0])) / (2 * np.pi)

    drift = phase(y) - phase(ref["truth"][: len(y)])
    valid = bool(np.min(np.linalg.norm(y, axis=1)) > 1.0e-7)
    out.update(
        phase_valid=valid, phase_min_radius=float(np.min(np.linalg.norm(y, axis=1)))
    )
    if not escaped and valid:
        out.update(
            phase_cycles=float(drift[-1]), phase_max_cycles=float(abs(drift).max())
        )
    slices = sorted(
        set([1, min(n, c["frozen_periods"]), n] + [v for v in [25, 50, 100] if v <= n])
    )
    for k in slices:
        if len(y) > k * m:
            out[f"peak_{k}"] = float(np.max(err[: k * m + 1]))
            out[f"end_{k}"] = float(err[k * m])
            if valid:
                out[f"drift_{k}"] = float(drift[k * m])
    # At the physical terminal time, compare to the predicted position on the locked solution.
    if not escaped and orb is not None:
        fraction = (n * t / period) % 1
        z = (
            orb[0]
            if fraction < 1e-12
            else ivp(model.rhs, orb[0], period * fraction)[-1]
        )
        out["terminal_lock_residual"] = float(np.linalg.norm(y[-1] - z))
    traces = dict(error=err.astype("f4"), phase=drift.astype("f4"), trajectory=y[::m])
    if orb is not None:
        traces["orbit"] = orb
    return out, traces
