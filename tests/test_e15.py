"""E15 measures and verdict (experiments v33, E15): one test per invariant in e15.__provenance__."""

from __future__ import annotations

import math

import numpy as np
import pytest

from Staged_PINN_Solar import e15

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
    return e15.band_masks(VOLTS, COUNT, WINDOW, t_ref)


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
    err = e15.sign_errors(T_PRED, T_REF, COUNT)
    assert np.flatnonzero(err[0]).tolist() == [0, 4]
    assert not err[1].any()  # padded entries never count
    measured = e15.measures(T_PRED, T_REF, VOLTS, COUNT, WINDOW)
    assert measured["sign_low"].tolist() == [1, 0]
    assert measured["sign_window"].tolist() == [0, 0]
    assert measured["sign_voc"].tolist() == [1, 0]


def test_crossing_premature_absent_multiple():
    t_ref = np.array([[1.0, 0.9, 0.8, 0.5, 0.1, -0.1]] * 4)
    t_pred = np.array([[1.0, 0.9, 0.8, 0.5, 0.1, -0.1],    # same crossing as the reference
                       [-0.1, 0.9, 0.8, 0.5, 0.1, -0.1],   # J(0) < 0: premature, two sign changes
                       [1.0, 0.9, 0.8, 0.5, 0.1, 0.05],    # never crosses: absent
                       [1.0, 0.9, -0.1, 0.5, 0.1, -0.1]])  # crosses early and again: premature, multiple
    c = e15.crossing_class(t_pred, t_ref, np.full(4, 6))
    assert c["premature"].tolist() == [False, True, False, True]
    assert c["absent"].tolist() == [False, False, True, False]
    assert c["multiple"].tolist() == [False, True, False, True]


def test_sign_table_counts_curves_per_band():
    t = e15.sign_table(e15.measures(T_PRED, T_REF, VOLTS, COUNT, WINDOW))
    assert (t["curves_with_sign_error"], t["sign_errors"]) == (1, 2)
    assert (t["curves_low"], t["curves_window"], t["curves_voc"]) == (1, 0, 1)
    assert (t["curves_premature"], t["curves_absent"], t["curves_multiple"], t["curves_crossing_any"]) == (1, 0, 1, 1)


def test_seed_average_is_the_per_device_mean():
    assert e15.seed_average([np.array([0.1, 0.3]), np.array([0.3, 0.1])]).tolist() == pytest.approx([0.2, 0.2])
    with pytest.raises(ValueError):
        e15.seed_average([np.array([0.1, NAN]), np.array([0.3, 0.1])])
    with pytest.raises(ValueError):
        e15.seed_average([np.array([0.1, 0.2]), np.array([0.3])])


def test_summary_counts_devices_within_one_percent():
    dev = {"pred_pce_pp": np.array([20.1, 20.3, 19.0]), "true_pce_pp": np.array([20.0, 20.0, 20.0]),
           "pce_w_pred_pp": np.array([20.0, 20.0, 20.1]), "pce_w_true_pp": np.array([20.0, 20.0, 20.0]),
           "pred_jsc_mAcm2": np.array([30.0, 30.0, 31.0]), "true_jsc_mAcm2": np.array([30.0, 30.0, 30.0]),
           "pred_voc_mV": np.array([800.0, NAN, 801.0]), "true_voc_mV": np.array([800.0, 800.0, 800.0]),
           "pred_ff_pct": np.array([80.0, 80.0, 79.0]), "true_ff_pct": np.array([80.0, 80.0, 80.0]),
           "pred_vmp_mV": np.array([700.0, 700.0, 710.0]), "true_vmp_mV": np.array([700.0, 700.0, 700.0])}
    s = e15.summary(dev)
    assert s["within_1pct"] == 1  # 0.5 % in, 1.5 % and 5 % out
    assert s["pce_MAE_pp"] == pytest.approx((0.1 + 0.3 + 1.0) / 3)
    assert s["voc_MAE_mV"] == pytest.approx(0.5) and s["voc_MAE_mV_undefined"] == 1
    assert s["pce_w_MAE_pp"] == pytest.approx(0.1 / 3)
    assert np.isnan(e15.mean_sd([0.2])["sd"]) and e15.mean_sd([0.1, 0.3])["sd"] == pytest.approx(np.sqrt(0.02))


def test_data_scales_are_the_declared_constants():
    # the five s_c of the parameters table of experiments v33, E15, and train_r19 trains with exactly these
    from Staged_PINN_Solar import train_r19

    assert e15.DATA_SCALES == {"phi": 0.00865213119493999, "phi_n": 0.014670124485981616,
                               "phi_p": 0.009359910209395628, "Jn": 0.0016446567037440676,
                               "Jp": 0.0016811414010394349}
    assert tuple(e15.DATA_SCALES) == train_r19.CHANNELS
    assert train_r19.DATA_SCALES is e15.DATA_SCALES
    # the flag that read the scales from another run is gone: argparse refuses it
    with pytest.raises(SystemExit):
        train_r19.main(["--arm", "all", "--seed", "1", "--experiment", "T", "--out", "x", "--scales-from", "h.json"])


def _history(physics_weight, rows):
    """A history.json shaped like train_r19's: epoch 0 is validation only, then one row of train terms per epoch."""
    cfg = {"physics_weight": physics_weight,
           "physics_terms_with_gradient": ["poisson", "continuidad_n", "transporte_n", "transporte_p"]}
    epochs = [{"epoch": 0, "val": {}}]
    for i, row in enumerate(rows, start=1):
        terms = {c: 1.0 for c in e15.DATA_CHANNELS}
        terms.update(poisson=1e4, continuidad_n=5e3, continuidad_p=5e3, transporte_n=7e9, transporte_p=1e8)
        terms.update(row)
        epochs.append({"epoch": i, "train_terms": terms})
    return {"config": cfg, "epochs": epochs}


def test_stability_ratio_is_over_the_epoch_one_mean_of_the_loss_terms():
    # an E12-like explosion of the electron transport term: 1.3e16 times its epoch-1 mean
    h = _history(1.0, [{}, {"transporte_n": 7e9 * 50}, {"transporte_n": 7e9 * 1.3e16}])
    s = e15.stability(h)
    assert s["max_term"] == "transporte_n" and s["max_epoch"] == 3
    assert s["max_ratio"] == pytest.approx(1.3e16)
    assert s["epochs_over_limit"] == 1 and not e15.stable(s, True)
    # a random-init epoch 1 of 1e9-1e10 is the reference, never a failure by itself
    calm = e15.stability(_history(1.0, [{}, {"transporte_n": 7e9 * 0.01}]))
    assert calm["epochs_over_limit"] == 0 and e15.stable(calm, True)
    # the control arm has no physics in its loss: its physics terms never decide, the data channels do
    ctl = e15.stability(_history(0.0, [{}, {"transporte_n": 7e9 * 1e6}]))
    assert ctl["terms"] == list(e15.DATA_CHANNELS) and ctl["epochs_over_limit"] == 0
    assert e15.stability(_history(0.0, [{}, {"Jn": 2e3}]))["epochs_over_limit"] == 1
    # the hole continuity term is logged only and never decides
    assert e15.stability(_history(1.0, [{}, {"continuidad_p": 5e3 * 1e6}]))["epochs_over_limit"] == 0


def test_nonfinite_term_or_parameter_is_unstable():
    torch = pytest.importorskip("torch")
    s = e15.stability(_history(1.0, [{}, {"poisson": math.nan}]))
    assert s["epochs_over_limit"] == 1 and s["max_ratio"] == math.inf
    ok = e15.stability(_history(1.0, [{}]))
    assert e15.params_finite({"w": torch.ones(3), "step": torch.tensor(4)})
    bad = {"w": torch.tensor([1.0, float("inf")])}
    assert not e15.params_finite(bad) and not e15.stable(ok, e15.params_finite(bad))
    with pytest.raises(ValueError):
        e15.stability({"config": {"physics_weight": 1.0, "physics_terms_with_gradient": []}, "epochs": []})


def _dev(err, window_err=0.01, seed=0, n=e15.DEVICES):
    jit = np.random.default_rng(seed).uniform(0.9, 1.1, n)
    true = np.full(n, 20.0)
    d = {"pred_pce_pp": true + err * jit, "true_pce_pp": true,
         "pce_w_pred_pp": true + window_err * jit, "pce_w_true_pp": true}
    for key in ("p95dev_poisson", "p95dev_continuidad_n", "p95dev_transporte_n", "p95dev_transporte_p"):
        d[key] = jit
    return d


STABLE = {"stability": {"epochs_over_limit": 0}, "finite": True}
UNSTABLE = {"stability": {"epochs_over_limit": 3}, "finite": True}


def _all(trainings=None, all_err=0.01, control_err=0.5, all_window=0.01):
    trainings = trainings or {(a, s): STABLE for a in e15.ARMS for s in e15.CRITERION_SEEDS}
    evals = {}
    for s in e15.CRITERION_SEEDS:
        evals[("all", s)] = _dev(all_err, all_window, seed=s)
        evals[("control", s)] = _dev(control_err, seed=10 + s)
    return trainings, evals


def test_criterion_needs_stability_and_the_paired_pce_test():
    c = e15.criterion(*_all())
    assert c["status"] == "met" and c["stability_met"] and c["wilcoxon_full_curve_met"] and c["window_ratio_met"]
    # an unstable `all` training fails the criterion whatever the PCE says
    tr, ev = _all()
    tr[("all", 3)] = UNSTABLE
    c = e15.criterion(tr, ev)
    assert c["status"] == "not met" and c["stability_by_seed"] == {"2": True, "3": False}
    # an unstable control does not decide part (i)
    tr, ev = _all()
    tr[("control", 2)] = UNSTABLE
    assert e15.criterion(tr, ev)["status"] == "met"
    # physics worse on the full curve: the Wilcoxon part fails
    assert e15.criterion(*_all(all_err=0.5, control_err=0.01))["status"] == "not met"
    # window PCE MAE of all above 1.10 times control's
    c = e15.criterion(*_all(all_window=0.02))
    assert c["status"] == "not met" and c["window_ratio"] == pytest.approx(2.0, rel=0.1)
    # seed 1 (or any other seed) never decides
    tr, ev = _all()
    ev[("all", 1)] = _dev(9.0)
    assert e15.criterion(tr, ev)["status"] == "met"


def test_criterion_pending_until_every_criterion_run_exists():
    tr, ev = _all()
    del tr[("control", 3)]
    c = e15.criterion(tr, ev)
    assert c["status"] == "pending" and c["missing_trainings"] == ["control seed 3"]
    tr, ev = _all()
    del ev[("all", 2)]
    c = e15.criterion(tr, ev)
    assert c["status"] == "pending" and c["missing_evaluations"] == ["all seed 2"]
    tr[("all", 3)] = UNSTABLE
    assert e15.criterion(tr, ev)["status"] == "not met"
    for c in (e15.criterion(*_all()), e15.criterion(tr, ev)):
        result = {"devices": 374, "seeds": [2, 3], "stability": {}, "per_seed": {}, "seed_mean_sd": {"all": None},
                  "sign": {}, "criterion": c}
        assert e15.report(result).rstrip().splitlines()[-1].startswith(f"Criterion {c['status']}")


def test_evaluation_holds_every_key_the_verdict_reads():
    from Staged_PINN_Solar import physics_r19

    # the residual keys are evaluation.evaluate_set's p95dev_<term> for the physics terms of physics_r19
    assert set(e15.RESIDUAL_KEYS.values()) <= {f"p95dev_{t}" for t in physics_r19.PHYSICS_TERMS}
    full = {k: np.zeros(3) for k in e15.REQUIRED_DEVICE_KEYS}
    assert e15.missing_device_keys(full) == []
    del full["p95dev_transporte_p"]
    assert e15.missing_device_keys(full) == ["p95dev_transporte_p"]
