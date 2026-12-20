"""Compute the full spectrum along the relaxed one-period trajectory.

For a nonstationary autonomous cycle the tangent multiplier is one. In a
time-periodic field the determinant alone does not determine stability.
Here we integrate the variational equation by RK4 and compare its
determinant with the exponential divergence integral.
"""

from __future__ import annotations

from typing import Optional

import torch

from .rho import learned_orbit, rho_on_orbit


def jacobian(model, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Analytic spatial Jacobian of the two-branch tanh model.

    x: (N, 2), t: (N,).  Returns (N, 2, 2) with row i = D_x f_i.
    """
    phi = model.time_features(t)
    rows = []
    for fc1, bt, fc3 in [
        (model.fc1_time_1, model.b_time_1, model.fc3_time_1),
        (model.fc1_time_2, model.b_time_2, model.fc3_time_2),
    ]:
        pre = x @ fc1.weight.t() + bt(phi)  # (N, P)
        d = 1.0 - torch.tanh(pre) ** 2  # (N, P)
        rows.append((d * fc3.weight[0]) @ fc1.weight)
    return torch.stack(rows, dim=1)  # (N, 2, 2)


def monodromy(
    model, anchor, n_pts: int = 2001, n_relax_periods: int = 8
) -> Optional[dict]:
    """Spectrum of the one-period monodromy on the learned orbit.

    Returns the moduli of both eigenvalues (``lam_min`` <= ``lam_max``),
    ``det_M``, and the divergence-integral surrogate ``rho_div`` for the
    cross-check det M = exp(int div).  Returns ``None`` only when the
    relaxation leaves the sanity ball or produces a non-finite state, which
    is the sole test applied by ``learned_orbit``; closure and degeneracy of
    the orbit are tested by ``relaxed_proxy``, not here.
    """
    if not torch.is_tensor(anchor):
        anchor = torch.tensor(anchor, dtype=torch.float32)
    orb = learned_orbit(
        model,
        anchor,
        n_relax_periods=n_relax_periods,
        n_pts=n_pts,
    )
    if orb is None:
        return None
    orbit_x, orbit_t = orb
    with torch.no_grad():
        J = jacobian(model, orbit_x, orbit_t).double()
        xm = 0.5 * (orbit_x[:-1] + orbit_x[1:])
        tm = 0.5 * (orbit_t[:-1] + orbit_t[1:])
        Jm = jacobian(model, xm, tm).double()
        V = torch.eye(2, dtype=torch.float64)
        for k in range(n_pts - 1):
            h = float(orbit_t[k + 1] - orbit_t[k])
            k1 = J[k] @ V
            k2 = Jm[k] @ (V + 0.5 * h * k1)
            k3 = Jm[k] @ (V + 0.5 * h * k2)
            k4 = J[k + 1] @ (V + h * k3)
            V = V + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        mods = sorted(float(torch.abs(e)) for e in torch.linalg.eigvals(V))
        det = float(torch.det(V))
        rho_div = float(rho_on_orbit(model, orbit_x, orbit_t))
    return {"lam_min": mods[0], "lam_max": mods[1], "det_M": det, "rho_div": rho_div}
