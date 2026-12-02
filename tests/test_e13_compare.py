"""scripts/e13_compare.py: the E13 verdict (experiments v24, E13) on synthetic evaluation files shaped like
eval_e11_ventana.py's output and synthetic training histories."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "e13_compare.py"
spec = importlib.util.spec_from_file_location("e13_compare", SCRIPT)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

N = 374
UID = np.array([f"{'InP' if i % 2 else 'Si'}/dev_{i:04d}" for i in range(N)])
MATERIAL = np.array([u.split("/")[0] for u in UID])


def _arrays(transport, poisson=0.05, continuity=0.02, pce_err=0.01, uid=UID):
    jitter = np.random.default_rng(0).uniform(0.9, 1.1, N)
    true = np.full(N, 20.0)
    return {"uid": uid, "material": MATERIAL,
            "p95dev_poisson": poisson * jitter, "p95dev_continuidad_n": continuity * jitter,
            "p95dev_continuidad_p": continuity * jitter,
            "p95dev_transporte_n_mV": transport * jitter, "p95dev_transporte_p_mV": transport * jitter,
            "pce_w_pred_pp": true + pce_err * jitter, "pce_w_true_pp": true}


def _write(folder: Path, arm: str, mae: float, arrays: dict, ck="best_pce", epoch=490):
    folder.mkdir(parents=True, exist_ok=True)
    phys = {k: {"p95": float(np.quantile(arrays[f"p95dev_{k}"], .95))}
            for k in ("poisson", "continuidad_n", "transporte_n_mV", "transporte_p_mV")}
    s = {"arm": arm, "checkpoint": ck, "epoch": epoch,
         "set374": {"pce_w": {"MAE_pp": mae, "within_1pct": N}, "physics": phys}}
    (folder / f"{arm}_{ck}.json").write_text(json.dumps(s))
    np.savez(folder / f"{arm}_{ck}.npz", **arrays)


def _history(path: Path, experiment, arm, totals, decisions=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    h = {"config": {"experiment": experiment, "arm": arm},
         "epochs": [{"epoch": 0, "val": {}}] + [{"epoch": i + 1, "lr": 1e-5, "train_terms": {"total": t}}
                                                for i, t in enumerate(totals)]}
    if decisions is not None:
        h["lr_decisions"] = decisions
    path.write_text(json.dumps(h))
    return path


def _run(tmp_path, e13_transport, e13_pce=0.016, e12_pce=0.016, control_decisions=()):
    e11, e12, e13, runs = (tmp_path / n for n in ("e11", "e12", "e13", "runs"))
    _write(e12, "all", e12_pce, _arrays(0.06, poisson=0.04))
    _write(e11, "control", 0.015, _arrays(0.05, poisson=0.10))
    _write(e13, "all", e13_pce, _arrays(e13_transport, poisson=0.04))
    _write(e13, "control", 0.015, _arrays(0.05, poisson=0.10))
    flat = [100.0] * 30
    _history(runs / "all" / "seed_1" / "history.json", "E13", "all", flat,
             [{"epoch": 40, "reason": "slope", "lr_before": 5e-5, "lr_after": 2.5e-5}])
    _history(runs / "control" / "seed_1" / "history.json", "E13", "control", flat, list(control_decisions))
    e12h = _history(tmp_path / "e12h.json", "E12", "all", [100.0, 50.0, 600.0, 40.0, 500.0])
    e11h = _history(tmp_path / "e11h.json", "E11", "control", flat)
    out = tmp_path / "out"
    argv = sys.argv
    sys.argv = ["e13_compare.py", "--e13", str(e13), "--e12", str(e12), "--e11", str(e11), "--e13-runs", str(runs),
                "--e12-history", str(e12h), "--e11-control-history", str(e11h), "--out", str(out)]
    try:
        C.main()
    finally:
        sys.argv = argv
    return json.loads((out / "e13_comparison.json").read_text()), out


def test_primary_met_when_transport_drops_and_pce_within_ratio(tmp_path):
    r, out = _run(tmp_path, e13_transport=0.04)
    c = r["criterion"]
    assert c["primary_met"] and c["pce_ratio_E13_all_over_E12_all"] == pytest.approx(1.0)
    assert r["paired_tests"]["E13_all_minus_E12_all"]["transport_p_mV"]["lower"] == N
    assert (out / "e13_lr.png").stat().st_size > 0 and (out / "e13_comparison.md").exists()
    assert set(r["by_material"]) == {"InP", "Si"}


def test_primary_not_met_when_pce_ratio_exceeds_limit(tmp_path):
    c = _run(tmp_path, e13_transport=0.04, e13_pce=0.0177)[0]["criterion"]
    assert c["pce_ratio_E13_all_over_E12_all"] == pytest.approx(1.10625)
    assert not c["primary_met"]


def test_primary_not_met_when_transport_does_not_drop(tmp_path):
    assert not _run(tmp_path, e13_transport=0.06)[0]["criterion"]["primary_met"]


def test_e11_criterion_within_e13_and_lr_reductions(tmp_path):
    r, _ = _run(tmp_path, e13_transport=0.04)
    c = r["criterion"]
    assert c["e11_ratios_all_vs_control"]["poisson_p95"] == pytest.approx(0.4)
    assert not c["e11_criterion_all_vs_control"]  # continuity ratio 1.0 > 0.5
    assert r["lr"]["E13_all"]["reductions"] == 1 and not r["lr"]["E13_all"]["never_reduced"]
    assert r["lr"]["E13_control"]["never_reduced"]


def test_explosion_epochs_counted_against_previous_minimum():
    h = {"epochs": [{"epoch": 0}] + [{"epoch": i + 1, "train_terms": {"total": t}}
                                     for i, t in enumerate([100.0, 50.0, 600.0, 40.0, 500.0, math.inf, 30.0])]}
    # 600 > 10 x 50, 500 > 10 x 40, inf; 30 is a new minimum; epoch 0 (no train_terms) is skipped
    assert C.explosion_epochs(h) == [3, 5, 6]
    h["epochs"][5]["train_terms"]["total"] = 400.0  # exactly 10 x 40 is not an explosion
    assert C.explosion_epochs(h) == [3, 6]


def test_history_identity_is_guarded(tmp_path):
    e11, e12, e13, runs = (tmp_path / n for n in ("e11", "e12", "e13", "runs"))
    _write(e12, "all", 0.016, _arrays(0.06))
    _write(e11, "control", 0.015, _arrays(0.05))
    _write(e13, "all", 0.016, _arrays(0.05))
    _write(e13, "control", 0.015, _arrays(0.05))
    _history(runs / "all" / "seed_1" / "history.json", "E12", "all", [1.0])  # an E12 run written as E13
    _history(runs / "control" / "seed_1" / "history.json", "E13", "control", [1.0])
    e12h = _history(tmp_path / "e12h.json", "E12", "all", [1.0])
    e11h = _history(tmp_path / "e11h.json", "E11", "control", [1.0])
    argv = sys.argv
    sys.argv = ["e13_compare.py", "--e13", str(e13), "--e12", str(e12), "--e11", str(e11), "--e13-runs", str(runs),
                "--e12-history", str(e12h), "--e11-control-history", str(e11h), "--out", str(tmp_path / "o")]
    try:
        with pytest.raises(ValueError, match="E13_all"):
            C.main()
    finally:
        sys.argv = argv
