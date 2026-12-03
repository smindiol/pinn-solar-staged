"""E14 measurement rules (experiments v27, E14): one test per invariant in e14.__provenance__."""

from __future__ import annotations

import numpy as np
import pytest

from Staged_PINN_Solar import e14

NAN = np.nan
# two devices padded to K = 6: device 0 stores 6 voltages, device 1 stores 4
VOLTS = np.array([[0.0, 0.05, 0.10, 0.15, 0.20, 0.25],
                  [0.0, 0.10, 0.20, 0.30, NAN, NAN]])
COUNT = np.array([6, 4])
WINDOW = np.array([[1, 2, 3], [0, 1, 2]])
T_REF = np.array([[1.0, 0.9, 0.8, 0.5, 0.1, -0.1],
                  [1.0, 0.8, -0.1, -0.3, NAN, NAN]])
# device 0 is wrong at V = 0 and just below Voc; device 1 is right everywhere (its padding holds junk)
T_PRED = np.array([[-0.2, 0.9, 0.8, 0.5, -0.1, -0.1],
                   [1.0, 0.8, -0.1, -0.3, 5.0, -5.0]])


def _masks(t_ref=T_REF):
    return e14.band_masks(VOLTS, COUNT, WINDOW, t_ref)


def test_low_band_is_zero_to_0_15_volts_on_stored_voltages():
    m = _masks()["low"]
    assert m[0].tolist() == [True, True, True, True, False, False]
    assert m[1].tolist() == [True, True, False, False, False, False]


def test_window_band_is_the_nine_window_indices():
    m = _masks()["window"]
    assert np.flatnonzero(m[0]).tolist() == [1, 2, 3]
    assert np.flatnonzero(m[1]).tolist() == [0, 1, 2]


def test_voc_band_brackets_the_reference_crossing():
    m = _masks()["voc"]
    assert np.flatnonzero(m[0]).tolist() == [4, 5]
    assert np.flatnonzero(m[1]).tolist() == [1, 2]  # crossing at index 2, not the last two stored voltages
    never = _masks(np.where(np.isnan(T_REF), NAN, 1.0))["voc"]
    assert np.flatnonzero(never[0]).tolist() == [4, 5]
    assert np.flatnonzero(never[1]).tolist() == [2, 3]


def test_sign_errors_ignore_padding():
    err = e14.sign_errors(T_PRED, T_REF, COUNT)
    assert np.flatnonzero(err[0]).tolist() == [0, 4]
    assert not err[1].any()  # padded entries never count
    counts = e14.band_counts(err, _masks())
    assert counts["low"].tolist() == [1, 0]
    assert counts["window"].tolist() == [0, 0]
    assert counts["voc"].tolist() == [1, 0]


def test_crossing_premature_absent_multiple():
    t_ref = np.array([[1.0, 0.9, 0.8, 0.5, 0.1, -0.1]] * 4)
    t_pred = np.array([[1.0, 0.9, 0.8, 0.5, 0.1, -0.1],    # same crossing as the reference
                       [-0.1, 0.9, 0.8, 0.5, 0.1, -0.1],   # J(0) < 0: premature, two sign changes
                       [1.0, 0.9, 0.8, 0.5, 0.1, 0.05],    # never crosses: absent
                       [1.0, 0.9, -0.1, 0.5, 0.1, -0.1]])  # crosses early and again: premature, multiple
    c = e14.crossing_class(t_pred, t_ref, np.full(4, 6))
    assert c["premature"].tolist() == [False, True, False, True]
    assert c["absent"].tolist() == [False, False, True, False]
    assert c["multiple"].tolist() == [False, True, False, True]


def test_r_substitution_replaces_only_r_inside_the_block():
    t_pred = np.array([[-0.2, 0.9, 0.7]])
    ir_pred = np.array([[1.25, 0.1, 0.3]]); ir_true = np.array([[0.05, 0.4, 0.9]])
    sub = e14.substitute_r(t_pred, ir_pred, ir_true, np.array([[True, False, False]]))
    assert sub[0, 0] == pytest.approx(1.0)  # -0.2 + 1.25 - 0.05: only R changes, G stays
    assert sub[0, 1:].tolist() == [0.9, 0.7]


def test_fixed_errors_count_sign_errors_removed():
    t_ref = np.array([[0.95, 0.9, -0.05]])
    t_pred = np.array([[-0.2, 0.9, 0.1]])  # wrong at V = 0 and at the last voltage
    ig = np.ones((1, 3))
    ir_pred, ir_true = ig - t_pred, ig - t_ref
    low = np.array([[True, False, False]]); voc = np.array([[False, True, True]])
    n = np.array([3])
    assert e14.fixed_errors(t_pred, t_ref, ir_pred, ir_true, n, low).tolist() == [1]
    assert e14.fixed_errors(t_pred, t_ref, ir_pred, ir_true, n, voc).tolist() == [1]
    assert e14.fixed_errors(t_pred, t_ref, ir_pred, ir_true, n, low | voc).tolist() == [2]


def test_sign_table_counts_curves_and_removed_errors():
    ig = np.ones_like(T_PRED)
    m = e14.measures(T_PRED, T_REF, ig, ig - T_PRED, ig - T_REF, VOLTS, COUNT, WINDOW)
    assert m["sign_errors_total"].tolist() == [2, 0]
    assert m["fixed_low"].tolist() == [1, 0] and m["fixed_voc"].tolist() == [1, 0]
    assert m["t_quadrature_gap"].tolist() == pytest.approx([0, 0])
    assert m["ref_quadrature_gap"].tolist() == pytest.approx([0, 0])  # padding NaN never enters
    t = e14.sign_table(m)
    assert (t["curves_with_sign_error"], t["sign_errors"]) == (1, 2)
    assert (t["curves_low"], t["curves_window"], t["curves_voc"]) == (1, 0, 1)
    assert (t["curves_premature"], t["curves_absent"], t["curves_multiple"], t["curves_crossing_any"]) == (1, 0, 1, 1)
    assert (t["removed_by_dpv_r_low"], t["removed_by_dpv_r_voc"]) == (1, 1)


def test_seed_average_is_the_per_device_mean():
    assert e14.seed_average([np.array([0.1, 0.3]), np.array([0.3, 0.1])]).tolist() == pytest.approx([0.2, 0.2])
    with pytest.raises(ValueError):
        e14.seed_average([np.array([0.1, NAN]), np.array([0.3, 0.1])])
    with pytest.raises(ValueError):
        e14.seed_average([np.array([0.1, 0.2]), np.array([0.3])])


def test_summary_counts_devices_within_one_percent():
    dev = {"pred_pce_pp": np.array([20.1, 20.3, 19.0]), "true_pce_pp": np.array([20.0, 20.0, 20.0]),
           "pce_w_pred_pp": np.array([20.0, 20.0, 20.1]), "pce_w_true_pp": np.array([20.0, 20.0, 20.0]),
           "pred_jsc_mAcm2": np.array([30.0, 30.0, 31.0]), "true_jsc_mAcm2": np.array([30.0, 30.0, 30.0]),
           "pred_voc_mV": np.array([800.0, NAN, 801.0]), "true_voc_mV": np.array([800.0, 800.0, 800.0]),
           "pred_ff_pct": np.array([80.0, 80.0, 79.0]), "true_ff_pct": np.array([80.0, 80.0, 80.0]),
           "pred_vmp_mV": np.array([700.0, 700.0, 710.0]), "true_vmp_mV": np.array([700.0, 700.0, 700.0])}
    s = e14.summary(dev)
    assert s["within_1pct"] == 1  # 0.5 % in, 1.5 % and 5 % out
    assert s["pce_MAE_pp"] == pytest.approx((0.1 + 0.3 + 1.0) / 3)
    assert s["voc_MAE_mV"] == pytest.approx(0.5) and s["voc_MAE_mV_undefined"] == 1
    assert s["pce_w_MAE_pp"] == pytest.approx(0.1 / 3)
    assert np.isnan(e14.mean_sd([0.2])["sd"]) and e14.mean_sd([0.1, 0.3])["sd"] == pytest.approx(np.sqrt(0.02))
