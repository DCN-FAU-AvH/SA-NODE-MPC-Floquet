"""One-period monodromy of a learned planar flow along its own orbit.

The Floquet loss trains the scalar divergence surrogate

    rho_tilde_T = exp( int_0^That div_x f_Theta )                        (*)

which, by Liouville's formula, equals det M for the one-period stroboscopic
monodromy M of the learned flow.  For an autonomous planar field the tangent
multiplier is pinned at one and det M is the transverse multiplier itself, so
(*) certifies transverse contraction.  For the time-periodic encoded field
there is no trivial unit multiplier, and det M = lam_1 lam_2 does not control
rho(M) = max_i |lam_i|, which is the quantity that governs stability.

This module computes the full spectrum of M, so that certification can be
based on rho(M) rather than on det M.  It integrates the variational equation

    V' = D_x f_Theta(gamma_Theta(t), t) V,   V(0) = I,

by RK4 along the relaxed learned orbit, with the Jacobian at the internal
stages taken at midpoint states.
"""

from __future__ import annotations

from typing import Optional

import torch

from floquet.rho import learned_orbit, rho_on_orbit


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
        pre = x @ fc1.weight.t() + bt(phi)            # (N, P)
        d = 1.0 - torch.tanh(pre) ** 2                # (N, P)
        rows.append((d * fc3.weight[0]) @ fc1.weight)
    return torch.stack(rows, dim=1)                   # (N, 2, 2)


def monodromy(model, anchor, n_pts: int = 2001,
              n_relax_periods: int = 8) -> Optional[dict]:
    """Spectrum of the one-period monodromy on the learned orbit.

    Returns the moduli of both eigenvalues (``lam_min`` <= ``lam_max``),
    ``det_M``, and the divergence-integral surrogate ``rho_div`` for the
    cross-check det M = exp(int div).  Returns ``None`` only when the
    relaxation leaves the sanity ball or produces a non-finite state, which
    is the sole test applied by ``learned_orbit``; closure and degeneracy of
    the orbit are tested by ``rho_certificate``, not here.
    """
    if not torch.is_tensor(anchor):
        anchor = torch.tensor(anchor, dtype=torch.float32)
    orb = learned_orbit(
        model, anchor, n_relax_periods=n_relax_periods, n_pts=n_pts,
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
    return {"lam_min": mods[0], "lam_max": mods[1],
            "det_M": det, "rho_div": rho_div}
