"""Invariants of the E13 learning-rate rule (experiments v24, E13)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from Staged_PINN_Solar import e13

STEPS = 4


def _feed(rule, losses, start=1):
    """Feed one loss per epoch from `start`; return the decisions taken."""
    out = []
    for i, v in enumerate(losses):
        d = rule.end_epoch(start + i, v)
        if d:
            out.append(d)
    return out


def _warm(rule, value=100.0):
    return _feed(rule, [value] * rule.cfg.warmup_epochs)


def _wiggle(n, level=50.0, slope=0.0, noise=0.0, first=0):
    return [level * math.exp(slope * (first + i)) * (1 + noise * (-1) ** i) for i in range(n)]


def test_t_quantile_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    assert e13.T95_18 == pytest.approx(stats.t.ppf(0.95, 18), rel=1e-12)


def test_slope_and_standard_error_are_ordinary_least_squares():
    rng = np.random.default_rng(0)
    x = np.arange(21, 41, dtype=float)
    y = np.exp(3.0 - 0.01 * x + 0.05 * rng.standard_normal(x.size))
    got = e13.slope_test(list(x), list(y))
    X = np.column_stack([np.ones_like(x), x])
    beta, ssr, *_ = np.linalg.lstsq(X, np.log(y), rcond=None)
    cov = ssr[0] / (x.size - 2) * np.linalg.inv(X.T @ X)
    assert got["slope"] == pytest.approx(beta[1], rel=1e-10)
    assert got["se"] == pytest.approx(math.sqrt(cov[1, 1]), rel=1e-10)
    assert got["upper"] == pytest.approx(beta[1] + e13.T95_18 * math.sqrt(cov[1, 1]), rel=1e-10)


def test_warmup_ramps_linearly_per_step_to_the_peak():
    rule = e13.AdaptiveLR(STEPS)
    cfg, warm = rule.cfg, rule.cfg.warmup_epochs * STEPS
    assert rule.lr_for(0) == pytest.approx(cfg.start + (cfg.peak - cfg.start) / warm)
    lrs = [rule.lr_for(i) for i in range(warm)]
    assert np.allclose(np.diff(lrs), (cfg.peak - cfg.start) / warm)
    assert rule.lr_for(warm - 1) == pytest.approx(cfg.peak)
    assert rule.lr_for(warm) == rule.lr_for(warm + 1000) == cfg.peak


def test_significant_decline_keeps_the_lr():
    rule = e13.AdaptiveLR(STEPS)
    _warm(rule)
    # -1 % per epoch with 0.5 % alternating noise: the slope stays significantly negative
    assert _feed(rule, _wiggle(80, slope=-0.01, noise=0.005), start=21) == []
    assert rule.current == rule.cfg.peak


def test_flat_loss_halves_the_lr_after_a_full_window():
    rule = e13.AdaptiveLR(STEPS)
    _warm(rule)
    decisions = _feed(rule, _wiggle(20, noise=0.05), start=21)
    assert [d["epoch"] for d in decisions] == [40]
    d = decisions[0]
    assert d["reason"] == "slope" and d["upper"] >= 0
    assert d["lr_before"] == rule.cfg.peak and d["lr_after"] == rule.cfg.peak * 0.5
    assert rule.lr_for(10 ** 6) == rule.cfg.peak * 0.5
    # epoch 39 alone (19 epochs after the warm-up) is never tested
    rule2 = e13.AdaptiveLR(STEPS)
    _warm(rule2)
    assert _feed(rule2, _wiggle(19, noise=0.05), start=21) == []


def test_every_change_restarts_the_window():
    rule = e13.AdaptiveLR(STEPS)
    _warm(rule)
    decisions = _feed(rule, _wiggle(60, noise=0.05), start=21)
    assert [d["epoch"] for d in decisions] == [40, 60, 80]
    assert rule.current == pytest.approx(rule.cfg.peak / 8)


def test_explosion_guard_halves_in_the_same_epoch():
    rule = e13.AdaptiveLR(STEPS)
    _warm(rule)
    _feed(rule, _wiggle(5, level=50.0, slope=-0.01), start=21)
    low = min(rule.losses.values())
    assert rule.end_epoch(26, 9.9 * low) is None
    d = rule.end_epoch(27, 10.5 * low)
    assert d["reason"] == "explosion" and d["epoch"] == 27 and d["lr_after"] == rule.cfg.peak * 0.5
    assert rule.last_change == 27
    # a non-finite loss is an explosion too
    assert rule.end_epoch(28, math.inf)["reason"] == "explosion"
    # the next slope test waits a full window after the last change
    assert _feed(rule, _wiggle(19, noise=0.05), start=29) == []


def test_guard_during_warmup_scales_the_whole_ramp():
    rule = e13.AdaptiveLR(STEPS)
    cfg, warm = rule.cfg, rule.cfg.warmup_epochs * STEPS
    before = [rule.lr_for(i) for i in range(warm)]
    _feed(rule, [100.0] * 4)
    d = rule.end_epoch(5, 2000.0)
    assert d["reason"] == "explosion" and d["epoch"] == 5
    assert rule.scale == 0.5 and rule.current == pytest.approx(cfg.peak * 0.5)
    assert [rule.lr_for(i) for i in range(warm)] == pytest.approx([0.5 * v for v in before])
    assert rule.lr_for(warm) == pytest.approx(cfg.peak * 0.5)
    # the window still starts at the end of the warm-up
    assert rule.last_change == cfg.warmup_epochs


def test_lr_never_goes_below_the_floor():
    rule = e13.AdaptiveLR(STEPS)
    _warm(rule)
    _feed(rule, _wiggle(300, noise=0.05), start=21)
    assert rule.current == rule.cfg.floor
    lrs = [d["lr_after"] for d in rule.decisions]
    assert min(lrs) == rule.cfg.floor and lrs.count(rule.cfg.floor) == 1  # a no-op at the floor is not recorded
    assert all(b < a for a, b in zip([rule.cfg.peak] + lrs, lrs))
    # during the warm-up the guard keeps the peak at or above the floor
    w = e13.AdaptiveLR(STEPS)
    _feed(w, [1.0])
    for e in range(2, 12):
        w.end_epoch(e, 1e6 * e)
    assert w.current == pytest.approx(w.cfg.floor)
