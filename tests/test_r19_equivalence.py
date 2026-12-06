"""The src pipeline reproduces the lab pipeline that trained and evaluated E11-E14 (commit 6176122), except for the
transport residual, which follows r19 Eq. 48.

Golden outputs were produced on the workstation by running the lab code once on E12 'all' seed 1 last.pt, one training
batch (seed 1) and the 195 val devices (R19_GOLDEN, default the data-disk copy). Needs CUDA and base_fixed; run on the
workstation. Never reads the test split.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from Staged_PINN_Solar import evaluation, sampling, train_r19
from Staged_PINN_Solar.state_decoder import DecoderScales, fields_and_refs
from Staged_PINN_Solar.state_network import StateNetwork

GOLDEN = Path(os.environ.get("R19_GOLDEN", "/media/labdatos/DATOS/TDG/r19_migration/golden"))
pytestmark = pytest.mark.skipif(not (GOLDEN / "golden.pt").is_file() or not torch.cuda.is_available(),
                                reason="golden outputs or CUDA not available")
SAME_FORM = ("poisson", "continuidad_n", "continuidad_p")


@pytest.fixture(scope="module")
def env():
    g = torch.load(GOLDEN / "golden.pt", map_location="cpu", weights_only=False)
    train, cohorts, _ = train_r19.load_sets("val195", "cuda")
    st = DecoderScales(train)
    model = StateNetwork(train.x.shape[1]).to("cuda")
    model.load_state_dict(torch.load(g["checkpoint"], map_location="cpu", weights_only=False)["model"], strict=True)
    return g, train, cohorts[0], st, model


def close(a, b, rtol=1e-10, atol=0.0):
    a, b = (np.asarray(x.detach().cpu() if torch.is_tensor(x) else x, dtype=float) for x in (a, b))
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)


def test_sets_and_decoder_scales_match_lab(env):
    g, train, val, st, _ = env
    assert [str(u) for u in train.uids] == g["train_uids"] and [str(u) for u in val.uids] == g["val_uids"]
    for key, value in st.as_dict().items():
        assert value == g["stats"][key], key


def test_initial_weights_match_lab_seed_one():
    lab = torch.load(GOLDEN / "init_seed1.pt", map_location="cpu", weights_only=False)
    torch.manual_seed(1)
    ours = StateNetwork(16).state_dict()
    assert list(ours) == list(lab)
    assert all(torch.equal(ours[k], lab[k]) for k in lab)


def test_batch_rows_and_sampled_points_match_lab(env):
    g, train, _, _, _ = env
    rows = torch.randperm(len(train.d), generator=torch.Generator().manual_seed(1)).to("cuda")[:train_r19.BATCH]
    assert torch.equal(rows.cpu(), g["rows"])
    lo, hi = sampling.transition_zones(train)
    idx = sampling.draw(lo, hi, rows, torch.Generator(device="cuda").manual_seed(1))
    assert torch.equal(idx.cpu(), g["idx"])


def test_decoded_fields_data_terms_and_physics_match_lab(env):
    g, train, _, st, model = env
    d, k, idx = g["d"].cuda(), g["k"].cuda(), g["idx"].cuda()
    model.train()
    ctx, pred, ref = fields_and_refs(model, train, st, d, k)
    assert close(ctx.T, g["ctx_T"])
    for a, b in zip(pred, g["pred"]):
        assert close(a, b)
    for a, b in zip(ref, g["ref"]):
        assert close(a, b, rtol=0)
    terms = train_r19.data_terms(pred, ref, g["scales"])
    phys = train_r19.physics_terms(model, train, st, d, idx, ctx)
    for key in (*evaluation.CHANNELS, *SAME_FORM):
        value = terms[key] if key in terms else phys[key]
        assert float(value) == pytest.approx(g["terms"][key], rel=1e-9), key
    for key in ("transporte_n", "transporte_p"):     # r19 form: finite, and not r18's value
        assert np.isfinite(float(phys[key])) and float(phys[key]) != pytest.approx(g["terms"][key], rel=1e-3)


def test_validation_matches_lab_except_transport(env):
    g, _, val, st, model = env
    v = evaluation.validate(model, (val,), st)["val195"]
    lab = g["validate"]["val195"]
    for key, value in lab["pce"].items():
        assert v["pce"][key] == pytest.approx(value, rel=1e-9), key
    for key, value in lab["mse"].items():
        assert v["mse"][key] == pytest.approx(value, rel=1e-9), key
    for key in SAME_FORM:
        for stat, value in lab["phys"][key].items():
            assert v["phys"][key][stat] == pytest.approx(value, rel=1e-6), (key, stat)
    assert set(v["phys"]) == {*SAME_FORM, "transporte_n", "transporte_p"}
    print("validation:", json.dumps(v["pce"]))


def test_e14_measures_match_lab_except_transport(env):
    g, _, val, st, model = env
    model.eval()
    dev, _ = evaluation.evaluate_set(model, val, st)
    dev.update(evaluation.window_fom(model, val, st))
    cur = evaluation.curves(model, val, st)
    for key, value in g["eval_val"].items():
        if "transporte" in key:
            continue
        rtol = 1e-6 if key.startswith("p95dev_") else 1e-9
        assert close(dev[key], value, rtol=rtol), key
    for key, value in g["curves_val"].items():
        assert close(cur[key], value), key
