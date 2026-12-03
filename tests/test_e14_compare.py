"""scripts/e14_compare.py: the E14 verdict (experiments v27, E14) on synthetic files shaped like eval_e14.py's output."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "e14_compare.py"
spec = importlib.util.spec_from_file_location("e14_compare", SCRIPT)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

N = 374
K = 6
UID = np.array([f"{'InP' if i % 2 else 'Si'}/dev_{i:04d}" for i in range(N)])


def _write(folder: Path, arm: str, seed: int, err: float, window_err: float = 0.01, uid=UID, low_errors: int = 0):
    folder.mkdir(parents=True, exist_ok=True)
    jit = np.random.default_rng(10 * seed + (arm == "all")).uniform(0.9, 1.1, N)
    true = np.full(N, 20.0)
    t_ref = np.tile([1.0, 0.9, 0.8, 0.5, 0.1, -0.1], (N, 1))
    sign = np.full(N, low_errors)
    zeros = np.zeros(N, dtype=int)
    d = {"uid": uid, "material": np.array([u.split("/")[0] for u in uid]), "count": np.full(N, K),
         "volts": np.tile(np.linspace(0.0, 0.5, K), (N, 1)), "window_idx": np.tile([1, 2, 3], (N, 1)),
         "jgen_mAcm2": np.full(N, 30.0), "curve_T": t_ref, "curve_T_ref": t_ref,
         "pred_pce_pp": true + err * jit, "true_pce_pp": true,
         "pce_w_pred_pp": true + window_err * jit, "pce_w_true_pp": true,
         "p95dev_poisson": 0.05 * jit, "p95dev_continuidad_n": 0.02 * jit,
         "p95dev_transporte_n_mV": 3.0 * jit, "p95dev_transporte_p_mV": 3.0 * jit,
         "sign_errors_total": sign, "sign_low": sign, "sign_window": zeros, "sign_voc": zeros,
         "cross_premature": zeros.astype(bool), "cross_absent": zeros.astype(bool), "cross_multiple": zeros.astype(bool),
         "fixed_low": sign, "fixed_voc": zeros}
    for key, value in (("jsc_mAcm2", 30.0), ("voc_mV", 800.0), ("ff_pct", 80.0), ("vmp_mV", 700.0)):
        d[f"pred_{key}"] = np.full(N, value) + jit
        d[f"true_{key}"] = np.full(N, value)
    np.savez(folder / f"{arm}_seed{seed}.npz", **d)
    meta = {"arm": arm, "seed": seed, "checkpoint": "last", "epoch": 500, "run": f"/runs/{arm}/seed_{seed}"}
    (folder / f"{arm}_seed{seed}.json").write_text(json.dumps(meta))


def _seeds(folder, seeds, all_err=0.01, control_err=0.5, **kw):
    for s in seeds:
        _write(folder, "all", s, all_err, **kw)
        _write(folder, "control", s, control_err, **kw)


def test_criterion_met_when_physics_lowers_the_full_curve_error(tmp_path):
    _seeds(tmp_path, (1, 2, 3))
    c = C.compare(tmp_path)[0]["criterion"]
    assert c["status"] == "met" and c["wilcoxon_full_curve_met"] and c["window_ratio_met"]
    assert c["paired_all_minus_control"]["pce_full_error_pp"]["median_diff"] < 0


def test_window_ratio_above_limit_fails_the_criterion(tmp_path):
    for s in (2, 3):
        _write(tmp_path, "all", s, 0.01, window_err=0.02)
        _write(tmp_path, "control", s, 0.5, window_err=0.01)
    c = C.compare(tmp_path)[0]["criterion"]
    assert c["wilcoxon_full_curve_met"] and not c["window_ratio_met"]
    assert c["window_ratio"] == pytest.approx(2.0, rel=0.05) and c["status"] == "not met"


def test_seed_1_never_decides(tmp_path):
    _write(tmp_path, "all", 1, 0.5)       # seed 1 favours control ...
    _write(tmp_path, "control", 1, 0.01)
    _seeds(tmp_path, (2, 3))              # ... seeds 2 and 3 favour all
    c = C.compare(tmp_path)[0]["criterion"]
    assert c["status"] == "met" and c["seeds"] == [2, 3]
    assert c["paired_all_minus_control"]["pce_full_error_pp"]["median_diff"] == pytest.approx(-0.49, abs=0.06)


def test_pending_until_both_criterion_seeds_exist(tmp_path):
    _seeds(tmp_path, (1, 2))
    result = C.compare(tmp_path)[0]
    assert result["criterion"] == {"status": "pending", "missing": ["all seed 3", "control seed 3"]}
    assert result["seeds_2_3"] == {"all": None, "control": None}
    assert "Criterion pending" in C.report(result)


def test_seed_group_mean_and_sd(tmp_path):
    _seeds(tmp_path, (1, 2, 3))
    result = C.compare(tmp_path)[0]
    per = [result["per_seed"][f"all_seed{s}"]["pce_MAE_pp"] for s in (2, 3)]
    g = result["seeds_2_3"]["all"]["pce_MAE_pp"]
    assert g["mean"] == pytest.approx(np.mean(per)) and g["sd"] == pytest.approx(np.std(per, ddof=1))
    assert result["seeds_1_3"]["control"]["within_1pct"]["seeds"] == 3


def test_sign_table_reads_the_stored_measures(tmp_path):
    _seeds(tmp_path, (2,), low_errors=1)
    t = C.compare(tmp_path)[0]["sign"]["control_seed2"]
    assert (t["curves_low"], t["curves_window"], t["curves_voc"]) == (N, 0, 0)
    assert (t["removed_by_dpv_r_low"], t["removed_by_dpv_r_voc"]) == (N, 0)


def test_refuses_a_different_device_order(tmp_path):
    _write(tmp_path, "all", 2, 0.01)
    _write(tmp_path, "control", 2, 0.5, uid=UID[::-1])
    with pytest.raises(ValueError, match="device order"):
        C.compare(tmp_path)


def test_main_writes_the_report_and_the_figure(tmp_path):
    _seeds(tmp_path / "eval", (1, 2, 3))
    C.main(["--eval", str(tmp_path / "eval"), "--out", str(tmp_path / "out")])
    out = tmp_path / "out"
    assert json.loads((out / "e14_comparison.json").read_text())["criterion"]["status"] == "met"
    assert "Criterion met" in (out / "e14_comparison.md").read_text()
    assert (out / "figures" / "e14_curva_completa.png").stat().st_size > 0
