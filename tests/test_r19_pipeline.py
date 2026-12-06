"""Invariants of the r19 pipeline modules: dpv_set, state_network, state_decoder, sampling, evaluation, train_r19,
and physics_r19.residuals. Synthetic tests run anywhere; tests marked needs_data read a few TRAIN devices of the
frozen split (workstation ~/smindiola/data/base_fixed). Run on the workstation (no local runs)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from Staged_PINN_Solar import dpv_device, dpv_set, evaluation, sampling, state_decoder, train_r19
from Staged_PINN_Solar import dpv_discrete as dd
from Staged_PINN_Solar import physics_r19 as P19
from Staged_PINN_Solar.state_network import StateNetwork, features

ROOT = dpv_set.fixed_root()
needs_data = pytest.mark.skipif(not (ROOT / "base_fixed_train.h5").is_file(), reason="base_fixed not available")
F64 = torch.float64


@pytest.fixture(scope="module")
def train_subset():
    refs, rows = dpv_set.split_refs(ROOT, "train")
    specs = dpv_device.xi_specs(rows)
    picked, seen = [], {}
    for r in refs:
        if seen.get(r.material, 0) < 2:
            seen[r.material] = seen.get(r.material, 0) + 1
            picked.append(r)
    return dpv_set.DeviceSet(dpv_set.load_devices(picked, specs), "cpu"), picked


@pytest.fixture(scope="module")
def decoded(train_subset):
    data, _ = train_subset
    st = state_decoder.DecoderScales(data)
    torch.manual_seed(0)
    model = StateNetwork(data.x.shape[1])
    return data, st, model


# ----------------------------------------------------------------------------------------------- dpv_set
def test_split_files_are_the_frozen_split(tmp_path):
    with h5py.File(tmp_path / "base_fixed_train.h5", "w") as f:
        f.attrs["split_sha256"] = "0" * 64
        f.attrs["split"] = "train"
    with pytest.raises(ValueError, match="unexpected split file"):
        dpv_set.split_refs(tmp_path, "train")


def test_test_split_is_never_loaded(tmp_path):
    with pytest.raises(ValueError, match="not loadable"):
        dpv_set.split_refs(tmp_path, "test")


@needs_data
def test_inputs_are_train_minmax_onehot_and_junction(train_subset):
    data, refs = train_subset
    n_par = len(dpv_device.XI_PARAMS)
    x = data.x.double()
    assert x.shape[1] == n_par + len(dpv_set.MATERIALS) + 1
    assert bool(((x[:, :n_par] >= 0) & (x[:, :n_par] <= 1)).all())
    onehot = x[:, n_par:n_par + len(dpv_set.MATERIALS)]
    assert torch.equal(onehot.sum(1), torch.ones(len(refs), dtype=F64))
    for i, r in enumerate(refs):
        assert onehot[i, dpv_set.MATERIALS.index(r.material)] == 1
    nd, s = data.B.ND, data.B.S
    for i in range(len(refs)):
        j = int(torch.nonzero(torch.sign(nd[i, 1:]) != torch.sign(nd[i, :-1]))[0])
        assert x[i, -1].item() == pytest.approx(float((s[i, j] + s[i, j + 1]) / 2), rel=1e-6)


@needs_data
def test_jgen_is_mean_generation_times_length(train_subset):
    data, _ = train_subset
    B = data.B
    assert torch.allclose(data.jgen, B.G.mean(-1) * (B.XD[:, -1] - B.XD[:, 0]), rtol=1e-14, atol=0)


@needs_data
def test_window_is_six_below_and_two_above_vmp(train_subset):
    data, _ = train_subset
    idx = data.idx.cpu().numpy()
    assert idx.shape[1] == 9 and (np.diff(idx, axis=1) == 1).all() and (idx[:, 0] >= 1).all()
    for i in range(len(idx)):
        v = data.volts[i, :data.count[i]]
        assert idx[i, 6] == int(np.argmin(np.abs(v - data.vmp[i])))


@needs_data
def test_stored_currents_are_sg_of_stored_potentials(train_subset):
    data, _ = train_subset
    assert data.sg_relative <= dpv_set.SG_TOLERANCE
    saved = data.B.JN.clone()
    try:
        data.B.JN += 1e-3 * data.jgen[:, None, None]
        with pytest.raises(ValueError, match="differ from SG"):
            dpv_set.sg_consistency(data)
    finally:
        data.B.JN.copy_(saved)


# ----------------------------------------------------------------------------------------- state_network
def test_network_inputs_are_mapped_to_unit_interval_and_junction_features():
    s, x, vin = torch.tensor([0.0, 0.5, 1.0]), torch.tensor([[0.0, 1.0, 0.4]] * 3), torch.tensor([0.0, 0.5, 1.0])
    f = features(s, x, vin)
    assert torch.allclose(f[:, 0], 2 * s - 1) and torch.allclose(f[:, 1:3], 2 * x[:, :2] - 1)
    assert torch.allclose(f[:, 3], 2 * vin - 1)
    ds = s - 0.4
    assert torch.allclose(f[:, 4], ds) and torch.allclose(f[:, 5], 2 * ds.abs() - 1)
    assert torch.allclose(f[:, 6], torch.tanh(ds / 0.03))


def test_carrier_heads_start_from_baseline_rows():
    torch.manual_seed(3)
    net = StateNetwork(6)
    s, x, vin = torch.rand(5), torch.rand(5, 6), torch.rand(5)
    base = net.baseline(s, x, vin)
    raw = net.raw(s, x, vin)
    assert torch.allclose(raw[:, 1], base[:, 1], atol=1e-6) and torch.allclose(raw[:, 2], base[:, 2], atol=1e-6)
    assert torch.allclose(raw[:, 3], base[:, 3], atol=1e-6)


def test_same_seed_gives_same_initial_weights():
    torch.manual_seed(1); a = StateNetwork(16).state_dict()
    torch.manual_seed(1); b = StateNetwork(16).state_dict()
    torch.manual_seed(2); c = StateNetwork(16).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["carriers.0.profile.0.weight"], c["carriers.0.profile.0.weight"])


def test_raw_outputs_are_phi_qn_qp_and_half_difference():
    torch.manual_seed(4)
    net = StateNetwork(6)
    with torch.no_grad():
        for c in net.carriers:
            c.profile[-1].bias.add_(torch.randn(2))
    s, x, vin = torch.rand(7), torch.rand(7, 6), torch.rand(7)
    raw = net.raw(s, x, vin)
    n, p = net.carriers[0](s, x, vin), net.carriers[1](s, x, vin)
    assert torch.allclose(raw[:, 0], net.baseline(s, x, vin)[:, 0])
    assert torch.allclose(raw[:, 1], n[:, 0]) and torch.allclose(raw[:, 2], p[:, 0])
    assert torch.allclose(raw[:, 3], (n[:, 1] - p[:, 1]) / 2)
    assert net.raw_grid(s.reshape(1, 7), x[:1], vin[:1]).shape == (1, 7, 4)


# ----------------------------------------------------------------------------------------- state_decoder
def _st():
    return SimpleNamespace(a=1.0, A_phi=3.0, sig_n=2.0, sig_p=1.5, Zn=4.0, Zp_neg=3.0, v_max=1.0)


def test_contact_potentials_hold_by_construction():
    g = torch.Generator().manual_seed(5)
    s = torch.tensor([[0.0, 0.3, 1.0]] * 4, dtype=F64)
    q = torch.randn(4, 3, 3, generator=g) * 5
    phi0, phiL, v = (torch.randn(4, 1, generator=g, dtype=F64) for _ in range(3))
    v = v.abs() + 0.1
    cn, cp = torch.randn(4, 1, generator=g, dtype=F64), torch.rand(4, 1, generator=g, dtype=F64)
    phi, phin, phip = state_decoder.decode(q, s, phi0, phiL, v, cn, cp, _st())
    assert torch.allclose(phi[:, 0:1], phi0) and torch.allclose(phi[:, 2:3], phiL + v)
    assert torch.allclose(phin[:, 0:1], cn) and torch.allclose(phip[:, 2:3], -v - cp)


def test_hole_quasi_fermi_potential_is_nonpositive():
    g = torch.Generator().manual_seed(6)
    s = torch.linspace(0, 1, 50, dtype=F64)[None].expand(8, -1)
    q = torch.randn(8, 50, 3, generator=g) * 50
    v = torch.rand(8, 1, generator=g, dtype=F64) * 5 + 0.01
    cp = -v + 1e-6 + torch.rand(8, 1, generator=g, dtype=F64) * 3
    _, _, phip = state_decoder.decode(q, s, torch.zeros_like(v), torch.zeros_like(v), v, torch.zeros_like(v), cp,
                                      _st())
    assert float(phip.max()) <= 1e-12


def test_robin_offsets_solve_the_majority_contact_rows():
    B = SimpleNamespace(Nc=torch.tensor([2.0, 3.0], dtype=F64), Nv=torch.tensor([1.5, 0.7], dtype=F64),
                        Chi=torch.tensor([-1.0, -2.0], dtype=F64), Eg=torch.tensor([20.0, 30.0], dtype=F64),
                        PHI0=torch.tensor([0.5, -0.3], dtype=F64), PHIL=torch.tensor([-25.0, -40.0], dtype=F64),
                        Snl=7.0, Spr=9.0)
    d = torch.tensor([0, 1])
    Jn0, JpL, v = torch.tensor([0.3, 1.2], dtype=F64), torch.tensor([0.4, 0.8], dtype=F64), torch.tensor([10., 20.],
                                                                                                         dtype=F64)
    cn, cp = state_decoder.robin_offsets(B, d, Jn0, JpL, v)
    neq0 = B.Nc * torch.exp(B.Chi + B.PHI0)
    n0 = B.Nc * torch.exp(B.Chi + B.PHI0 + cn)                                    # phi(0) = phi0, phi_n(0) = cn
    peqL = B.Nv * torch.exp(-B.Chi - B.Eg - B.PHIL)
    pL = B.Nv * torch.exp(-B.Chi - B.Eg - (B.PHIL + v) - (-v - cp))              # phi(L) = phiL + v, phi_p = -v - cp
    assert torch.allclose(B.Snl * (n0 - neq0), Jn0, rtol=1e-12)
    assert torch.allclose(B.Spr * (pL - peqL), JpL, rtol=1e-12)


def _fake_eval(seed=7, M=3, S=11):
    g = torch.Generator().manual_seed(seed)
    model = SimpleNamespace(raw_grid=lambda s, x, vin: torch.randn(*s.shape, 4, generator=g))
    data = SimpleNamespace(x=torch.rand(M, 5))
    ctx = SimpleNamespace(vin=torch.rand(M), phi0=torch.zeros(M, 1, dtype=F64), phiL=torch.zeros(M, 1, dtype=F64),
                          v=torch.ones(M, 1, dtype=F64), cn=torch.zeros(M, 1, dtype=F64),
                          cp=torch.zeros(M, 1, dtype=F64), T=torch.randn(M, 1, generator=g, dtype=F64),
                          jg=torch.rand(M, 1, generator=g, dtype=F64) + 0.5)
    return model, data, ctx


def test_minority_currents_vanish_at_the_contacts():
    model, data, ctx = _fake_eval()
    s = torch.tensor([[state_decoder.F0, 0.4, state_decoder.FL]] * 3, dtype=F64)
    _, (jn, jp) = state_decoder.evaluate_at(model, data, _st(), torch.arange(3), s, ctx)
    assert torch.allclose(jn[:, 2], torch.zeros(3, dtype=F64), atol=1e-14)
    assert torch.allclose(jp[:, 0], torch.zeros(3, dtype=F64), atol=1e-14)


def test_currents_sum_to_the_terminal_current():
    model, data, ctx = _fake_eval(seed=8)
    s = torch.rand(3, 11, dtype=F64)
    _, (jn, jp) = state_decoder.evaluate_at(model, data, _st(), torch.arange(3), s, ctx)
    assert torch.allclose(jn + jp, (ctx.T * ctx.jg).expand_as(jn), rtol=1e-12)


@needs_data
def test_terminal_current_is_the_generation_recombination_quadrature(train_subset):
    data, _ = train_subset
    B, d, k = data.B, data.d, data.k
    pot = [B.POT[d, k, :, c] for c in range(3)]
    T = state_decoder.terminal_current(data, d, pot)
    ref = (B.JN[d, k] + B.JP[d, k]).mean(-1) / data.jgen[d]
    assert float((T - ref).abs().max() / ref.abs().max()) < 1e-3


@needs_data
def test_decoder_scales_are_train_window_statistics(train_subset):
    data, _ = train_subset
    st = state_decoder.DecoderScales(data)
    B = data.B
    pot = B.POT[torch.arange(B.D)[:, None], data.idx].numpy()
    v = B.V[torch.arange(B.D)[:, None], data.idx].numpy()[..., None]
    s = B.S.numpy()[:, None, :]
    line = B.PHI0.numpy()[:, None, None] + (B.PHIL.numpy()[:, None, None] + v - B.PHI0.numpy()[:, None, None]) * s
    assert st.A_phi == pytest.approx(np.std(pot[..., 0] - line, ddof=1), rel=1e-10)
    assert st.sig_n == pytest.approx(np.std(np.arcsinh(pot[..., 1]), ddof=1), rel=1e-10)
    assert st.v_max == pytest.approx(float(data.window_volts.max()))


# --------------------------------------------------------------------------------------------- sampling
@needs_data
def test_junction_nodes_bracket_the_junction(train_subset):
    data, _ = train_subset
    d = torch.arange(data.B.D)
    left, right = sampling.junction_nodes(data, d)
    s = data.B.S
    assert bool((s[d, left] < data.sj).all()) and bool((s[d, right] >= data.sj).all())


def test_transition_zone_contains_the_junction():
    dphi = np.zeros(50); dphi[20:30] = 1.0; dphi[10] = 1.0
    lo, hi = sampling.zone_hull(dphi, 24, 25, alpha=0.5)
    assert (lo, hi) == (20, 29)
    assert sampling.zone_hull(np.r_[np.ones(3), np.zeros(10)], 6, 7, alpha=0.5) == (6, 7)


def test_draw_returns_two_hundred_sorted_indices_with_contacts():
    rows = torch.arange(6)
    lo, hi = torch.tensor([200, 10, 480, 240, 6, 5]), torch.tensor([260, 20, 492, 241, 492, 6])
    idx = sampling.draw(lo, hi, rows, torch.Generator().manual_seed(0))
    assert idx.shape == (6, sampling.SAMPLES)
    assert bool((idx.diff(dim=1) > 0).all()) and int(idx.min()) >= 0 and int(idx.max()) <= dpv_set.N - 2
    for row in idx:
        assert set(range(5)) <= set(row.tolist()) and set(range(dpv_set.N - 6, dpv_set.N - 1)) <= set(row.tolist())


def test_draw_quota_is_half_zone_and_sides_split():
    idx = sampling.draw(torch.tensor([200]), torch.tensor([400]), torch.arange(1), torch.Generator().manual_seed(1))
    i = idx[0]
    inner = i[(i >= 5) & (i < dpv_set.N - 6)]
    assert int(((inner >= 200) & (inner <= 400)).sum()) == 95
    assert int((inner < 200).sum()) == 47 and int((inner > 400).sum()) == 48
    narrow = sampling.draw(torch.tensor([250]), torch.tensor([259]), torch.arange(1), torch.Generator().manual_seed(1))
    assert int(((narrow[0] >= 250) & (narrow[0] <= 259)).sum()) == 10


# ------------------------------------------------------------------------------------------ physics_r19
def test_residuals_differentiate_the_fields_in_x():
    M, S = 2, 6
    L = torch.tensor([[2.0], [3.0]], dtype=F64)
    m = SimpleNamespace(eps=torch.tensor([[11.], [9.]], dtype=F64), mn=torch.tensor([[5.], [7.]], dtype=F64),
                        mp=torch.tensor([[2.], [3.]], dtype=F64), Chi=torch.tensor([[-1.], [-2.]], dtype=F64),
                        Eg=torch.tensor([[40.], [30.]], dtype=F64), Nc=torch.tensor([[1.], [2.]], dtype=F64),
                        Nv=torch.tensor([[2.], [1.]], dtype=F64), tn=torch.tensor([[1e3], [1e4]], dtype=F64),
                        tp=torch.tensor([[1e3], [1e4]], dtype=F64), Et=torch.zeros(2, 1, dtype=F64),
                        Br=torch.zeros(2, 1, dtype=F64), Cn=torch.zeros(2, 1, dtype=F64),
                        Cp=torch.zeros(2, 1, dtype=F64))
    a = torch.tensor([[0.7], [-0.4]], dtype=F64)

    def at(s):
        return a * s ** 2 - 20, 0.3 * s - 1, -0.2 * s - 21, 0.5 * s, 1 - 0.5 * s

    s_n = torch.rand(M, S, dtype=F64).requires_grad_(); s_f = torch.rand(M, S, dtype=F64).requires_grad_()
    G, nd = torch.rand(M, S, dtype=F64), torch.randn(M, S, dtype=F64)
    gmax, jgen = torch.tensor([[2.0], [1.0]], dtype=F64), torch.tensor([[0.5], [0.8]], dtype=F64)
    r = P19.residuals(at, s_n, s_f, L, m, G, nd, gmax, jgen)
    sn, sf = s_n.detach(), s_f.detach()
    phi, phin, phip, _, _ = at(sn)
    n, p = dd.n_density(m, phi, phin), dd.p_density(m, phi, phip)
    R = dd.recombination(m, n, p)
    assert torch.allclose(r["poisson"], P19.poisson(m.eps, 2 * a / L ** 2, n, p, nd), rtol=1e-12)
    assert torch.allclose(r["continuidad_n"], P19.continuity(0.5 / L, G, R, gmax, "n"), rtol=1e-12)
    assert torch.allclose(r["continuidad_p"], P19.continuity(-0.5 / L, G, R, gmax, "p"), rtol=1e-12)
    phf, pnf, ppf, jnf, jpf = at(sf)
    nf, pf = dd.n_density(m, phf, pnf), dd.p_density(m, phf, ppf)
    assert torch.allclose(r["transporte_n"], P19.transport(jnf, m.mn, nf, 0.3 / L, jgen), rtol=1e-12)
    assert torch.allclose(r["transporte_p"], P19.transport(jpf, m.mp, pf, -0.2 / L, jgen), rtol=1e-12)


# -------------------------------------------------------------------------------------------- evaluation
@needs_data
def test_full_curve_pce_compares_terminal_current_at_every_stored_voltage(decoded):
    data, st, model = decoded
    pred, ref = evaluation.terminal_curves(model, data, st)
    VM = data.B.VM.numpy()
    assert np.array_equal(np.isfinite(pred), VM) and np.array_equal(np.isfinite(ref), VM)
    stored = ((data.B.JN + data.B.JP).mean(-1) * evaluation.J0).numpy()
    assert np.allclose(ref[VM], stored[VM], rtol=1e-14, atol=0)


@needs_data
def test_validation_residuals_are_eq48_without_tau(decoded):
    data, st, model = decoded
    d, k = data.d[:4], data.k[:4]
    r = evaluation.window_residuals(model, data, st, d, k)
    assert set(r) == set(P19.PHYSICS_TERMS)
    jl, _ = sampling.junction_nodes(data, d)
    nodes, faces = r["poisson"][1], r["transporte_n"][1]
    for row, j in enumerate(jl.tolist()):
        excluded = set(np.nonzero(~nodes[row].numpy())[0].tolist())
        assert excluded == {0, dpv_set.N - 1, j - 1, j, j + 1, j + 2}
        assert set(np.nonzero(~faces[row].numpy())[0].tolist()) == {j - 2, j - 1, j, j + 1, j + 2}
    ctx = state_decoder.context(model, data, st, d, k)
    s_f = data.sf[d].double().clone().requires_grad_()
    pot, (jn, _) = state_decoder.evaluate_at(model, data, st, d, s_f, ctx)
    dphin = torch.autograd.grad(pot[1].sum(), s_f)[0] / data.length[d].double()
    n = dd.n_density(ctx.m, pot[0], pot[1])
    expected = (jn - ctx.m.mn * n * dphin) / data.jgen[d].double()[:, None]
    assert torch.allclose(r["transporte_n"][0], expected.detach(), rtol=1e-9, atol=1e-12)


def test_validation_pools_cohorts_as_one_set():
    def raw(seed, D):
        g = np.random.default_rng(seed)
        return {"sq": dict.fromkeys(evaluation.CHANNELS, float(D)), "cnt": dict.fromkeys(evaluation.CHANNELS, D),
                "phys": {"poisson": g.random(10)}, "pce_pp": g.random(D), "pce_rel": g.random(D) * 2,
                "vmp_mv": g.random(D)}
    a, b = raw(0, 195), raw(1, 179)
    s = evaluation.summarise([a, b])
    assert s["pce"]["devices"] == 374
    assert s["pce"]["PCE_MAE_pp"] == pytest.approx(np.concatenate([a["pce_pp"], b["pce_pp"]]).mean())
    assert s["phys"]["poisson"]["p95"] == pytest.approx(
        np.quantile(np.concatenate([a["phys"]["poisson"], b["phys"]["poisson"]]), .95))


# --------------------------------------------------------------------------------------------- train_r19
@needs_data
def test_physics_terms_use_the_sampled_points_and_r19_residuals(decoded):
    data, st, model = decoded
    rows = torch.arange(3)
    lo, hi = sampling.transition_zones(data)
    idx = sampling.draw(lo, hi, rows, torch.Generator().manual_seed(0))
    d, k = data.d[rows], data.k[rows]
    ctx, _, _ = state_decoder.fields_and_refs(model, data, st, d, k)
    terms = train_r19.physics_terms(model, data, st, d, idx, ctx)
    full = evaluation.window_residuals(model, data, st, d, k)
    for key in ("poisson", "continuidad_n"):
        r, _ = full[key]
        jl, _ = sampling.junction_nodes(data, d)
        msk = P19.node_mask(idx, jl)
        expected = P19.masked_mean_square(r.gather(1, idx) / P19.TAU_P, msk)
        assert float(terms[key]) == pytest.approx(float(expected), rel=1e-5)  # float32 net, other batch shape
    r, _ = full["transporte_n"]
    jl, _ = sampling.junction_nodes(data, d)
    expected = P19.masked_mean_square(r.gather(1, idx) / P19.TAU_K, P19.face_mask(idx, jl))
    assert float(terms["transporte_n"]) == pytest.approx(float(expected), rel=1e-5)


def test_control_arm_has_no_physics_gradient():
    w = torch.ones(3, requires_grad=True)

    def terms():
        return ({c: (w * i).sum() for i, c in enumerate(evaluation.CHANNELS)},
                {k: (w ** 2).sum() * 100 for k in P19.PHYSICS_TERMS})
    P19.total_loss(*terms(), train_r19.ARMS["control"]).backward()
    assert torch.allclose(w.grad, torch.full((3,), 10.0 * sum(range(5))))
    w.grad = None
    P19.total_loss(*terms(), train_r19.ARMS["all"]).backward()
    assert not torch.allclose(w.grad, torch.full((3,), 10.0 * sum(range(5))))


def test_schedule_is_one_epoch_warmup_then_cosine_to_floor():
    f = train_r19.schedule(10, 100)
    assert f(0) == pytest.approx(0.1 * (train_r19.LR_FLOOR + (1 - train_r19.LR_FLOOR) * .5 * (1 + 1)))
    assert f(9) == pytest.approx(train_r19.LR_FLOOR + (1 - train_r19.LR_FLOOR) * .5 * (1 + math.cos(math.pi * 0.09)))
    assert f(100) == pytest.approx(train_r19.LR_FLOOR) and f(150) == pytest.approx(train_r19.LR_FLOOR)


def test_out_directory_is_never_overwritten(tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        train_r19.main(["--arm", "all", "--seed", "1", "--scales-from", "x.json", "--experiment", "T",
                        "--out", str(tmp_path / "run")])
