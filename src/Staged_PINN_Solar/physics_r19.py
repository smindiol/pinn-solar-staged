"""Continuous physics loss of proposal r19, Section 11 (Eqs. 48-49).

The residuals are evaluated on tensors the caller has already differentiated (automatic differentiation of the
network, `d/dx = (1/L) d/ds`), in deltapv's dimensionless units, with densities and recombination from
`dpv_discrete`:

    r_P    = (-eps phi'' - (p - n + N_dop)) / (q* tau_P),   q* = max(n, p, |N_dop|), evaluated without gradient
    r_C    = (J_n' + G - R) / (G_max tau_C)                  (electron continuity; the hole one is -r_C)
    r_K,q  = (J_q - mu_q c_q phi_q') / (J_gen tau_K)          (Eq. 6 as is, in the scale of the generation)

with tau_P = tau_C = tau_K = 1e-2. The transport residual carries no face width and no density divisor: r18's
Eq. 48 divided it by mu c (detached) and multiplied it by the face width, which weighted a minority carrier's error
by exp(2 Delta) and drove the explosions of E12-E14. Here the densities keep their gradient.

The loss (Eq. 49) is the mean of squares over the admitted points of each residual, and
L = 10 L_d + L_P + L_C + L_Kn + L_Kp; the hole continuity term is computed for the record only.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from . import dpv_discrete as dd

__provenance__ = {
    "revision": "research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r19.md",
    "sections": ["11"],
    "equations": ["48", "49"],
    "invariants": [
        "transport_residual_is_eq6_in_generation_scale",
        "transport_residual_has_no_density_divisor",
        "transport_gradient_flows_through_density",
        "poisson_residual_divides_by_detached_qstar",
        "continuity_residual_signs_and_scale",
        "admitted_points_exclude_contact_and_junction",
        "masked_mean_square_ignores_excluded_points",
        "loss_weights_are_ten_and_one",
        "residuals_differentiate_the_fields_in_x",
    ],
}

TAU_P = 1e-2
TAU_C = 1e-2
TAU_K = 1e-2
DATA_WEIGHT = 10.0
PHYSICS_TERMS = ("poisson", "continuidad_n", "continuidad_p", "transporte_n", "transporte_p")
GRADIENT_TERMS = ("poisson", "continuidad_n", "transporte_n", "transporte_p")


def poisson(eps, phi_xx, n, p, ndop, tau: float = TAU_P):
    """r_P of Eq. 48 at nodes; the local scale q* is evaluated without gradient."""
    qstar = torch.maximum(torch.maximum(n, p), ndop.abs()).detach()
    return (-eps * phi_xx - (p - n + ndop)) / qstar / tau


def continuity(j_x, G, R, gmax, carrier: str, tau: float = TAU_C):
    """r_C of Eq. 48 for electrons ('n': J' + G - R) or holes ('p': J' - G + R), scaled by the device's G_max."""
    if carrier == "n":
        return (j_x + G - R) / gmax / tau
    if carrier == "p":
        return (j_x - G + R) / gmax / tau
    raise ValueError(f"carrier must be 'n' or 'p', got {carrier!r}")


def transport(J, mu, density, dphi_q, jgen, tau: float = TAU_K):
    """r_K of Eq. 48 at faces: Eq. 6 as is, divided by J_gen and tau_K. No face width, no density divisor."""
    return (J - mu * density * dphi_q) / jgen / tau


def node_mask(idx, junction):
    """Admitted nodes of r_P and r_C: not the contact node 0 and not junction - 1 .. junction + 2 (Section 11)."""
    ju = junction[:, None] if junction.dim() == 1 else junction
    return (idx >= 1) & ((idx < ju - 1) | (idx > ju + 2))


def face_mask(idx, junction):
    """Admitted faces of r_K: not junction - 2 .. junction + 2 (Section 11)."""
    ju = junction[:, None] if junction.dim() == 1 else junction
    return (idx < ju - 2) | (idx > ju + 2)


def masked_mean_square(r, mask):
    """<r^2> over the admitted points (L_k of Eq. 49)."""
    m = mask.to(r.dtype)
    return (r.square() * m).sum() / m.sum()


def total_loss(data_terms: Mapping, physics_terms: Mapping, physics_weight: float = 1.0):
    """L of Eq. 49: 10 * sum of the data terms + physics_weight * (L_P + L_C + L_Kn + L_Kp).

    physics_weight is 1 for the physics arm and 0 for the control arm, which computes the physics terms only for the
    record. The hole continuity term never enters the sum."""
    loss = DATA_WEIGHT * sum(data_terms.values())
    if physics_weight:
        loss = loss + physics_weight * sum(physics_terms[k] for k in GRADIENT_TERMS)
    return loss


def residuals(at, s_n, s_f, L, m, G, ndop, gmax, jgen, taus=(TAU_P, TAU_C, TAU_K), create_graph=True):
    """Every residual of Eq. 48 by automatic differentiation of the fields.

    at(s) -> (phi, phi_n, phi_p, J_n, J_p) at points s [M, S] (float64, requiring grad); s_n are node positions, s_f
    face positions, both in units of the device length L [M, 1], so d/dx = (1 / L) d/ds. m holds the material
    constants [M, 1] (dpv_discrete names), G and ndop the generation and doping at s_n, gmax [M, 1] the device's
    max G and jgen [M, 1] its J_gen. Densities and R come from dpv_discrete. With create_graph=False the residuals
    carry no graph beyond phi'' (evaluation). taus=(1, 1, 1) gives the unscaled residuals.
    """
    for a in ("eps", "mn", "mp"):
        if getattr(m, a).shape[-1] != 1:
            raise ValueError(f"material attribute {a} is not per device")
    tau_p, tau_c, tau_k = taus
    phi, phin, phip, jn, jp = at(s_n)
    phi_f, phin_f, phip_f, jn_f, jp_f = at(s_f)

    def g(y, s, graph=create_graph):
        return torch.autograd.grad(y.sum(), s, create_graph=graph, retain_graph=True)[0] / L

    phi_xx = g(g(phi, s_n, True), s_n)
    n, p = dd.n_density(m, phi, phin), dd.p_density(m, phi, phip)
    R = dd.recombination(m, n, p)
    nf, pf = dd.n_density(m, phi_f, phin_f), dd.p_density(m, phi_f, phip_f)
    return {"poisson": poisson(m.eps, phi_xx, n, p, ndop, tau_p),
            "continuidad_n": continuity(g(jn, s_n), G, R, gmax, "n", tau_c),
            "continuidad_p": continuity(g(jp, s_n), G, R, gmax, "p", tau_c),
            "transporte_n": transport(jn_f, m.mn, nf, g(phin_f, s_f), jgen, tau_k),
            "transporte_p": transport(jp_f, m.mp, pf, g(phip_f, s_f), jgen, tau_k)}
