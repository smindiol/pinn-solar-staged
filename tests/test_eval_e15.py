"""eval_e15 (experiments v31, E15): run checks and the verdict, on synthetic runs and evaluation files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from Staged_PINN_Solar import e15, eval_e15  # noqa: E402

N = e15.DEVICES
UID = np.array([f"{'InP' if i % 2 else 'Si'}/dev_{i:04d}" for i in range(N)])


def _run(root: Path, arm: str, seed: int, explode: bool = False, finite: bool = True, experiment: str = "E15",
         epochs: int = 3, done: bool = True) -> Path:
    folder = root / arm / f"seed_{seed}"
    folder.mkdir(parents=True)
    weight = 1.0 if arm == "all" else 0.0
    cfg = {"experiment": experiment, "arm": arm, "seed": seed, "epochs": epochs, "physics_weight": weight,
           "physics_terms_with_gradient": ["poisson", "continuidad_n", "transporte_n", "transporte_p"],
           "proposal": "r20", "lr": 1e-4}
    rows = []
    for ep in range(1, epochs + 1):
        terms = {c: 1.0 / ep for c in e15.DATA_CHANNELS}
        terms.update(poisson=1e4, continuidad_n=5e3, continuidad_p=5e3, transporte_n=7e9, transporte_p=1e8)
        if explode and ep == epochs:
            terms["transporte_n"] = 7e9 * 1e16
        rows.append({"epoch": ep, "train_terms": terms})
    (folder / "history.json").write_text(json.dumps({"config": cfg, "epochs": [{"epoch": 0, "val": {}}] + rows}))
    w = torch.ones(4) if finite else torch.tensor([1.0, float("nan"), 1.0, 1.0])
    torch.save({"model": {"w": w}, "epoch": epochs}, folder / "last.pt")
    if done:
        (folder / "DONE").write_text("ok\n")
    return folder


def _eval(folder: Path, arm: str, seed: int, err: float, uid=UID) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    jit = np.random.default_rng(10 * seed + (arm == "all")).uniform(0.9, 1.1, N)
    true = np.full(N, 20.0)
    zeros = np.zeros(N, dtype=int)
    d = {"uid": uid, "pred_pce_pp": true + err * jit, "true_pce_pp": true,
         "pce_w_pred_pp": true + 0.01 * jit, "pce_w_true_pp": true,
         "p95dev_poisson": jit, "p95dev_continuidad_n": jit, "p95dev_transporte_n": jit, "p95dev_transporte_p": jit,
         "sign_errors_total": zeros, "sign_low": zeros, "sign_window": zeros, "sign_voc": zeros,
         "cross_premature": zeros.astype(bool), "cross_absent": zeros.astype(bool), "cross_multiple": zeros.astype(bool)}
    for key, value in (("jsc_mAcm2", 30.0), ("voc_mV", 800.0), ("ff_pct", 80.0), ("vmp_mV", 700.0)):
        d[f"pred_{key}"] = np.full(N, value) + jit
        d[f"true_{key}"] = np.full(N, value)
    np.savez(folder / f"{arm}_seed{seed}.npz", **d)


def _campaign(tmp_path: Path, explode_all_3: bool = False):
    runs, ev = tmp_path / "runs", tmp_path / "eval"
    for s in e15.CRITERION_SEEDS:
        _run(runs, "all", s, explode=explode_all_3 and s == 3)
        _run(runs, "control", s)
        _eval(ev, "all", s, 0.01)
        _eval(ev, "control", s, 0.5)
    return runs, ev


def test_evaluate_refuses_a_run_that_is_not_this_e15_training(tmp_path):
    ok = _run(tmp_path, "all", 2)
    assert eval_e15.check_run(ok, "all", 2, 3)["experiment"] == "E15"
    with pytest.raises(SystemExit, match="expected"):
        eval_e15.check_run(ok, "control", 2, 3)          # another arm
    with pytest.raises(SystemExit, match="expected"):
        eval_e15.check_run(ok, "all", 2, 500)            # not the declared epochs
    old = _run(tmp_path, "all", 3, experiment="E14")
    with pytest.raises(SystemExit, match="expected"):
        eval_e15.check_run(old, "all", 3, 3)             # a run of an earlier experiment
    running = _run(tmp_path, "control", 2, done=False)
    with pytest.raises(SystemExit, match="DONE"):
        eval_e15.check_run(running, "control", 2, 3)     # a training that did not finish
    with pytest.raises(SystemExit):
        eval_e15.evaluate(old, "all", 3, tmp_path / "out", epochs=3, device="cpu")
    assert not (tmp_path / "out").exists()


def test_verdict_reads_stability_from_history_and_last(tmp_path):
    runs, ev = _campaign(tmp_path)
    r = eval_e15.verdict(runs, ev, tmp_path / "v", epochs=3)
    assert r["criterion"]["status"] == "met"
    assert set(r["stability"]) == {"all_seed2", "all_seed3", "control_seed2", "control_seed3"}
    assert (tmp_path / "v" / "e15_verdict.md").read_text().rstrip().splitlines()[-1].startswith("Criterion met")
    assert json.loads((tmp_path / "v" / "e15_verdict.json").read_text())["criterion"]["status"] == "met"

    runs, ev = _campaign(tmp_path / "x", explode_all_3=True)
    r = eval_e15.verdict(runs, ev, tmp_path / "x" / "v", epochs=3)
    assert r["criterion"]["status"] == "not met" and r["stability"]["all_seed3"]["stability"]["max_ratio"] > 1e15

    runs = tmp_path / "y" / "runs"
    for s in e15.CRITERION_SEEDS:
        _run(runs, "all", s, finite=s == 2)
        _run(runs, "control", s)
    r = eval_e15.verdict(runs, tmp_path / "y" / "eval", tmp_path / "y" / "v", epochs=3)
    assert r["stability"]["all_seed3"]["finite"] is False and r["criterion"]["status"] == "not met"

    runs = tmp_path / "z" / "runs"
    _run(runs, "all", 2)
    r = eval_e15.verdict(runs, tmp_path / "z" / "eval", tmp_path / "z" / "v", epochs=3)
    assert r["criterion"]["status"] == "pending"


def test_verdict_refuses_a_different_device_order(tmp_path):
    runs, ev = _campaign(tmp_path)
    _eval(ev, "control", 3, 0.5, uid=UID[::-1])
    with pytest.raises(ValueError, match="device order"):
        eval_e15.verdict(runs, ev, tmp_path / "v", epochs=3)
    short = tmp_path / "short"
    _eval(short, "all", 2, 0.01, uid=UID[:10])
    with pytest.raises(ValueError):
        eval_e15.load_evals(short, (2,))
