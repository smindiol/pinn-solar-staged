"""E12 loss contract: the E11 physics arm with a single continuity term (experiments v22, E12).

The VMP22 hard decoder imposes Jn + Jp = T with T constant in x, so dJp/dx = -dJn/dx and the hole continuity
residual is, at every point, the electron continuity residual with the opposite sign. E11 summed both terms, which
counts continuity twice (effective weight 2 against 1 for Poisson and for each transport term). E12 keeps one
continuity term in the gradient; the hole continuity term is still computed and logged, without gradient, so that
every epoch records that it coincides with the electron one.

The physics terms themselves come unchanged from lab/VMP23_estructura/refina_fisica.py (physics_terms); this module
only decides which of them reach the gradient.
"""

from __future__ import annotations

from collections.abc import Mapping

__provenance__ = {
    "revision": "experiments-protocolo-experimental-de-la-pinn-por-etapas-sobre-dpv-v22.md",
    "sections": ["E12"],
    "experiments": ["E12"],
    "invariants": [
        "gradient_terms_are_poisson_one_continuity_two_transports",
        "hole_continuity_is_detached_and_kept_for_logging",
        "physics_loss_sums_only_gradient_terms",
        "continuity_identity_is_relative_difference",
    ],
}

# The five physics terms of E11 (refina_fisica.PHYS), in E11's order.
PHYS_E11 = ("poisson", "continuidad_n", "continuidad_p", "transporte_n", "transporte_p")
# E12: the terms that reach the gradient, and the term kept for the record only.
GRADIENT_TERMS = ("poisson", "continuidad_n", "transporte_n", "transporte_p")
LOGGED_ONLY = ("continuidad_p",)


def split_terms(phys: Mapping) -> dict:
    """Return the physics terms with the logged-only ones detached; all five keys are kept for the record."""
    missing = set(PHYS_E11) - set(phys)
    if missing:
        raise KeyError(f"physics terms missing: {sorted(missing)}")
    return {k: (t.detach() if k in LOGGED_ONLY else t) for k, t in phys.items()}


def physics_loss(terms: Mapping):
    """Sum of the E12 gradient terms (weight 1 each, as in E11)."""
    return sum(terms[k] for k in GRADIENT_TERMS)


def continuity_identity(terms: Mapping) -> float:
    """|C_n - C_p| / C_n of the two continuity terms (0 when they coincide, as the decoder implies)."""
    cn, cp = float(terms["continuidad_n"]), float(terms["continuidad_p"])
    return abs(cn - cp) / cn if cn else abs(cn - cp)
