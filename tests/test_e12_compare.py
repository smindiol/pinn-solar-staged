"""scripts/e12_compare.py: checkpoint selection, paired tests and the E12 verdict (experiments v22, E12), on
synthetic evaluation files shaped like eval_e11_ventana.py's output."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "e12_compare.py"
spec = importlib.util.spec_from_file_location("e12_compare", SCRIPT)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

N = 374
UID = np.array([f"{'InP' if i % 2 else 'Si'}/dev_{i:04d}" for i in range(N)])
MATERIAL = np.array([u.split("/")[0] for u in UID])


def _arrays(transport, poisson=0.05, continuity=0.02, pce_err=0.01, uid=UID):
    rng = np.random.default_rng(0)
    jitter = rng.uniform(0.9, 1.1, N)
    true = np.full(N, 20.0)
    return {"uid": uid, "material": MATERIAL,
            "p95dev_poisson": poisson * jitter, "p95dev_continuidad_n": continuity * jitter,
            "p95dev_continuidad_p": continuity * jitter,
            "p95dev_transporte_n_mV": transport * jitter, "p95dev_transporte_p_mV": transport * jitter,
            "pce_w_pred_pp": true + pce_err * jitter, "pce_w_true_pp": true}


def _write(folder: Path, arm: str, ck: str, epoch: int, mae: float, arrays: dict):
    folder.mkdir(parents=True, exist_ok=True)
    phys = {k: {"p95": float(np.quantile(arrays[f"p95dev_{k}"], .95))}
            for k in ("poisson", "continuidad_n", "transporte_n_mV", "transporte_p_mV")}
    s = {"arm": arm, "checkpoint": ck, "epoch": epoch,
         "set374": {"pce_w": {"MAE_pp": mae, "within_1pct": N}, "physics": phys}}
    (folder / f"{arm}_{ck}.json").write_text(json.dumps(s))
    np.savez(folder / f"{arm}_{ck}.npz", **arrays)


def _run(tmp_path, e12_transport, all_transport=0.06, control_transport=0.05):
    e11, e12 = tmp_path / "e11", tmp_path / "e12"
    _write(e11, "all", "best_pce", 487, 0.016, _arrays(all_transport, poisson=0.04))
    _write(e11, "control", "best_phys", 495, 0.015, _arrays(control_transport, poisson=0.10))
    _write(e12, "all", "best_pce", 490, 0.016, _arrays(e12_transport, poisson=0.04))
    out = tmp_path / "out"
    argv = sys.argv
    sys.argv = ["e12_compare.py", "--e12", str(e12), "--e11", str(e11), "--out", str(out)]
    try:
        C.main()
    finally:
        sys.argv = argv
    return json.loads((out / "e12_comparison.json").read_text())


def test_selection_lowest_window_pce_mae_ties_to_later_epoch(tmp_path):
    a = _arrays(0.05)
    _write(tmp_path, "all", "ep300", 300, 0.02, a)
    _write(tmp_path, "all", "ep400", 400, 0.02, a)
    _write(tmp_path, "all", "last", 500, 0.03, a)
    sel = C.select(tmp_path, "all")
    assert (sel["checkpoint"], sel["epoch"]) == ("ep400", 400)
    _write(tmp_path, "all", "best_pce", 250, 0.01, a)
    assert C.select(tmp_path, "all")["checkpoint"] == "best_pce"


def test_paired_all_zero_differences_give_p_one():
    x = np.linspace(1, 2, N)
    t = C.paired(x, x.copy())
    assert t == {"median_diff": 0.0, "p": 1.0, "lower": 0, "devices": N}


def test_primary_met_and_not_worse_than_control_explains_whole_gap(tmp_path):
    r = _run(tmp_path, e12_transport=0.04)
    c = r["criterion"]
    assert c["primary_met"] and c["transport_not_worse_than_control"]
    assert c["secondary_reading"] == "double weight explains the whole transport gap"
    assert r["paired_tests_E12_minus"]["E11_all"]["transport_n_mV"]["lower"] == N
    assert set(r["by_material"]) == {"InP", "Si"}


def test_primary_met_but_worse_than_control_explains_part(tmp_path):
    c = _run(tmp_path, e12_transport=0.055)["criterion"]
    assert c["primary_met"] and not c["transport_not_worse_than_control"]
    assert c["secondary_reading"] == "double weight explains part of the transport gap"


def test_primary_not_met_when_transport_does_not_drop(tmp_path):
    c = _run(tmp_path, e12_transport=0.06)["criterion"]
    assert not c["primary_met"]
    assert c["secondary_reading"] == "not applicable: primary not met"


def test_e11_ratio_criterion_against_control(tmp_path):
    c = _run(tmp_path, e12_transport=0.04)["criterion"]
    assert c["e11_ratios_vs_control"]["poisson_p95"] == pytest.approx(0.4)
    assert c["e11_ratios_vs_control"]["continuity_p95"] == pytest.approx(1.0)
    assert not c["e11_criterion_vs_control"]  # continuity ratio 1.0 > 0.5


def test_device_order_is_guarded(tmp_path):
    e11, e12 = tmp_path / "e11", tmp_path / "e12"
    _write(e11, "all", "last", 500, 0.02, _arrays(0.06))
    _write(e11, "control", "last", 500, 0.02, _arrays(0.05, uid=UID[::-1]))
    _write(e12, "all", "last", 500, 0.02, _arrays(0.05))
    argv = sys.argv
    sys.argv = ["e12_compare.py", "--e12", str(e12), "--e11", str(e11), "--out", str(tmp_path / "o")]
    try:
        with pytest.raises(ValueError, match="device order"):
            C.main()
    finally:
        sys.argv = argv
