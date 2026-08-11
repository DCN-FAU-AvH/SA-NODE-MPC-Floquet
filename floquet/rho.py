"""Differentiable Floquet certificate rho_T(Theta).

For d = 2 and a (periodically encoded) SA-NODE, the Liouville-Abel identity
gives the derivative of the first-return map at its fixed point as the
exponential of the divergence integrated along the learned periodic orbit
gamma_Theta:

    rho_T(Theta) = exp( int_0^{T_hat} div_x f_Theta(gamma_Theta(t), t) dt ).

This module evaluates the divergence analytically (tanh derivative) and the
integral by the trapezoid rule.  The orbit gamma_Theta is obtained by
relaxing the model's own flow onto its attractor (`learned_orbit`), so the
certificate is evaluated on the LEARNED orbit, matching the definition in
the paper.  During training the orbit samples are refreshed periodically and
treated as constants (detached); the divergence term stays differentiable in
Theta.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def divergence(model, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """div_x f_Theta at states x (N, 2) and times t (N,). Analytic, differentiable.

    Branch i produces component f_i, so
        d f_1 / d x_1 = (tanh'(pre_1) * W_1) @ A_1[:, 0],
        d f_2 / d x_2 = (tanh'(pre_2) * W_2) @ A_2[:, 1].
    The time encoding only shifts the pre-activations.
    """
    phi = model.time_features(t)
    pre1 = x @ model.fc1_time_1.weight.t() + model.b_time_1(phi)
    pre2 = x @ model.fc1_time_2.weight.t() + model.b_time_2(phi)
    d1 = 1.0 - torch.tanh(pre1) ** 2
    d2 = 1.0 - torch.tanh(pre2) ** 2
    df1 = (d1 * model.fc3_time_1.weight[0]) @ model.fc1_time_1.weight[:, 0]
    df2 = (d2 * model.fc3_time_2.weight[0]) @ model.fc1_time_2.weight[:, 1]
    return df1 + df2


def rho_on_orbit(model, orbit_x: torch.Tensor, orbit_t: torch.Tensor) -> torch.Tensor:
    """exp of the trapezoid integral of the divergence along (orbit_x, orbit_t)."""
    div = divergence(model, orbit_x, orbit_t)
    dt = orbit_t[1:] - orbit_t[:-1]
    integral = (0.5 * (div[:-1] + div[1:]) * dt).sum()
    return torch.exp(torch.clamp(integral, -20.0, 15.0))


@torch.no_grad()
def learned_orbit(
    model,
    anchor: torch.Tensor,
    n_relax_periods: int = 5,
    n_pts: int = 201,
    sanity_radius: float = 50.0,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Relax the model flow from `anchor` onto its attractor; sample one period.

    Returns (orbit_x (n_pts, 2), orbit_t (n_pts,)), detached, or None if the
    model flow left the sanity ball (early training / unstable model).
    Times are absolute and span one period after the relaxation, which is a
    legitimate parametrisation of gamma_Theta because f_Theta is exactly
    T_hat-periodic: relaxing for an integer number of periods keeps the time
    phase aligned.
    """
    T = model.T_hat
    x = anchor.reshape(1, -1).to(model.device).float()
    # Periodic encoding: relax over an integer number of periods in absolute
    # time (the phase of the encoding is unchanged when sampling starts).
    # Linear encoding (ablation arm): the original architecture is only
    # defined on the training window, so the clock is reset to 0 at each
    # period, matching its deployment protocol.
    periodic = getattr(model, "encoding", "periodic") == "periodic"
    for k in range(n_relax_periods):
        t_lo = k * T if periodic else 0.0
        ts = torch.linspace(t_lo, t_lo + T, model.time_steps_per_period)
        sol = model.integrate(x, ts)
        x = sol[-1]
        if not torch.isfinite(x).all() or x.norm() > sanity_radius:
            return None
    t0 = n_relax_periods * T if periodic else 0.0
    ts = torch.linspace(t0, t0 + T, n_pts)
    sol = model.integrate(x, ts)  # (n_pts, 1, 2)
    orbit_x = sol[:, 0, :].detach()
    if not torch.isfinite(orbit_x).all() or orbit_x.norm(dim=1).max() > sanity_radius:
        return None
    return orbit_x, ts.to(model.device)


def rho_certificate(
    model,
    anchor: torch.Tensor,
    n_relax_periods: int = 8,
    n_pts: int = 401,
    reference_diameter: Optional[float] = None,
) -> Optional[float]:
    """Final (evaluation-time) certificate: rho_T on the converged learned orbit.

    Returns None when no genuine periodic orbit is available: the relaxed
    flow diverged, failed to close up after one period, or collapsed to an
    equilibrium (orbit diameter below 20 percent of `reference_diameter`,
    when given).  A collapsed orbit would make the divergence integral
    spuriously small; refusing to certify it closes that loophole.
    """
    orb = learned_orbit(model, anchor, n_relax_periods=n_relax_periods, n_pts=n_pts)
    if orb is None:
        return None
    orbit_x, orbit_t = orb
    span = orbit_x.max(dim=0).values - orbit_x.min(dim=0).values
    diameter = float(span.norm())
    closure = float((orbit_x[-1] - orbit_x[0]).norm())
    if reference_diameter is not None and diameter < 0.2 * reference_diameter:
        return None            # degenerate: collapsed toward an equilibrium
    if closure > 0.25 * max(diameter, 1e-8):
        return None            # not periodic at the encoded period
    with torch.no_grad():
        return float(rho_on_orbit(model, orbit_x, orbit_t).item())
