"""Invariants of the E12 loss contract (experiments v22, E12): one continuity term in the gradient."""

from __future__ import annotations

import pytest
import torch

from Staged_PINN_Solar import e12


def _terms(cn=2.0, cp=2.0):
    vals = {"poisson": 3.0, "continuidad_n": cn, "continuidad_p": cp, "transporte_n": 5.0, "transporte_p": 7.0}
    return {k: torch.tensor(v, requires_grad=True) for k, v in vals.items()}


def test_gradient_terms_are_poisson_one_continuity_two_transports():
    assert e12.GRADIENT_TERMS == ("poisson", "continuidad_n", "transporte_n", "transporte_p")
    assert e12.LOGGED_ONLY == ("continuidad_p",)
    assert set(e12.GRADIENT_TERMS) | set(e12.LOGGED_ONLY) == set(e12.PHYS_E11)


def test_hole_continuity_is_detached_and_kept_for_logging():
    raw = _terms()
    out = e12.split_terms(raw)
    assert set(out) == set(raw)
    assert not out["continuidad_p"].requires_grad
    assert all(out[k].requires_grad for k in e12.GRADIENT_TERMS)
    with pytest.raises(KeyError):
        e12.split_terms({k: v for k, v in raw.items() if k != "transporte_p"})
    with pytest.raises(KeyError):
        e12.split_terms({**raw, "robin": torch.tensor(1.0, requires_grad=True)})


def test_physics_loss_sums_only_gradient_terms():
    raw = _terms()
    terms = e12.split_terms(raw)
    loss = e12.physics_loss(terms)
    assert float(loss) == pytest.approx(3.0 + 2.0 + 5.0 + 7.0)
    loss.backward()
    assert raw["continuidad_n"].grad is not None and float(raw["continuidad_n"].grad) == 1.0
    assert raw["continuidad_p"].grad is None
    # E11 summed all five: continuity entered twice.
    e11 = sum(raw[k] for k in e12.PHYS_E11)
    assert float(e11) - float(loss) == pytest.approx(2.0)


def test_continuity_identity_is_relative_difference():
    assert e12.continuity_identity(_terms(2.0, 2.0)) == 0.0
    assert e12.continuity_identity(_terms(2.0, 2.2)) == pytest.approx(0.1)
    assert e12.continuity_identity(_terms(0.0, 0.0)) == 0.0
    assert e12.continuity_identity(_terms(0.0, 1.0)) == float("inf")
