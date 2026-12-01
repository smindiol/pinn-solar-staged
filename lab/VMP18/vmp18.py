"""VMP18 paired carrier pilot. Builds on E9f calibration and VMP13's hard state.

Integrating AD over dPV intervals with train-only carrier context is a new
intervention. The pilot repeats no E-series or night-lab arm.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from scipy.signal import detrend
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "VMP13"))
import vmp13 as v13
from predict import per_device

v10, v6, v5, v3, v11 = v13.v10, v13.v6, v13.v5, v13.v3, v13.v11
N, K, dd = v10.N, v10.K, v3.dd
BATCH, PHYS_DEV, CHUNK, POINTS = 64, 16, 8, 64
SEED, WARM, CAL_EVERY, EVAL_EVERY = 0, 500, 50, 100
LR, LR_RATIO = 1e-4, 0.02
FIELDS = ("phi_n", "phi_p")
DATA = ("field", "shape")
M = {"sg": 0.022283160368164762, "cont": 0.20993124162912696}
REF_STEP = 24100
SPLIT_SHA = "b007aa06f8f26e6c45840f336eb9b2d6b81142252bdd5c152cebc4156c5033be"
RESULTS = Path.home() / "smindiola/runs/results"
GL_X, GL_W = np.polynomial.legendre.leggauss(3)
NRMSE_FLOOR = 1e-12  # kT, for held-out reporting only


class Carrier(nn.Module):
    raw = v13.Net13.raw

    def __init__(self, baseline, channel):
        super().__init__()
        self.channel = channel
        self.profile = copy.deepcopy(baseline.profile)
        old = self.profile[-1]
        self.profile[-1] = nn.Linear(old.in_features, 2, device=old.weight.device)
        sign = 1 if channel == 1 else -1
        with torch.no_grad():
            self.profile[-1].weight.copy_(torch.stack((old.weight[channel], sign * old.weight[3])))
            self.profile[-1].bias.copy_(torch.stack((old.bias[channel], sign * old.bias[3])))
        self.requires_grad_(True)


class Pair(nn.Module):
    def __init__(self, baseline):
        super().__init__()
        self.baseline = baseline.requires_grad_(False)
        self.carriers = nn.ModuleList(Carrier(baseline, c) for c in (1, 2))

    def raw(self, s, x, vin):
        phi = self.baseline.raw(s, x, vin)[:, 0]
        qn, un = self.carriers[0].raw(s, x, vin).unbind(-1)
        qp, up = self.carriers[1].raw(s, x, vin).unbind(-1)
        return torch.stack((phi, qn, qp, (un - up) / 2), -1)

    def voc(self, x):
        return self.baseline.voc(x)


def load_data(root, split, count, specs=None):
    with h5py.File(root / f"base_fixed_{split}.h5", "r") as f:
        if f.attrs.get("split_sha256") != SPLIT_SHA or f.attrs.get("split") != split:
            raise ValueError(f"Unexpected fixed {split} HDF5 provenance")
    devices, specs = v3.load_split(root, split, specs)
    uids = [ref.uid for ref, _, _ in devices]
    if len(uids) != count or len(set(uids)) != count:
        raise ValueError(f"Expected {count} unique {split} devices")
    materials = np.array([ref.material for ref, _, _ in devices])
    data = v13.Data13(devices, "cuda")
    B = data.B
    if (B.uids != uids or B.S.shape != (count, 500) or data.idx.shape != (count, 9)
            or not B.VM.gather(1, data.idx).all()
            or not (torch.diff(B.XD) > 0).all() or not (torch.diff(B.S) > 0).all()
            or not data.x.isfinite().all()
            or not (data.jgen.isfinite() & (data.jgen > 0)).all()):
        raise ValueError(f"Invalid {split} grids, states or device order")
    for values, edge in ((data.sf[:, 0], v13.v4.F0), (data.sf[:, -1], v13.v4.FL)):
        torch.testing.assert_close(values, torch.full_like(values, edge), rtol=0, atol=1e-12)
    return data, materials, specs


def load_reference(path, train):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict):
        raise ValueError("Invalid VMP13 checkpoint format")
    stats = ck.get("stats")
    if (type(ck.get("step")) is not int or ck["step"] != REF_STEP or not isinstance(stats, dict)
            or not all(isinstance(stats.get(n), dict) for n in ("mean", "std"))):
        raise ValueError(f"Expected VMP13 physics checkpoint at step {REF_STEP}")

    def finite(x):
        return type(x) in (float, int) and math.isfinite(x)

    for name, value in stats.items():
        if isinstance(value, dict):
            if name not in ("mean", "std") or set(value) != set(v3.CH):
                raise ValueError(f"Invalid saved statistic {name}")
            if not all(finite(x) and (name != "std" or x > 0) for x in value.values()):
                raise ValueError(f"Invalid saved statistic {name}")
        elif not finite(value):
            raise ValueError(f"Invalid saved statistic {name}")
    positive = ("v_max", "vmp_std", "pce_std", "A_phi", "sig_n", "sig_p", "a", "Zn", "Zp_neg", "us_std")
    if not all(finite(stats.get(n)) and stats[n] > 0 for n in positive):
        raise ValueError("Missing or nonpositive VMP13 train scales")
    if not all(finite(stats.get(n)) for n in ("vmp_mean", "us_mean")):
        raise ValueError("Missing VMP13 train means")
    if not math.isclose(stats["v_max"], float(train.window_volts.max()), rel_tol=1e-10):
        raise ValueError("Saved voltage scale disagrees with the frozen train window")
    baseline = v13.Net13(train.x.shape[1])
    if not all(isinstance(t, torch.Tensor) and t.dtype == torch.float32 and t.isfinite().all()
               for t in ck["model"].values()):
        raise ValueError("Invalid VMP13 parameter tensors")
    baseline.load_state_dict(ck["model"], strict=True)
    return Pair(baseline.to("cuda")).eval(), SimpleNamespace(**stats)


def raw_grid(model, s, x, vin):
    x_grid = x[:, None, :].expand(-1, s.shape[1], -1).flatten(0, 1)
    v_grid = vin[:, None].expand_as(s).flatten()
    return model.raw(s.float().flatten(), x_grid, v_grid).reshape(*s.shape, -1)


def active_q(q, channel):
    zero = torch.zeros_like(q)
    return torch.stack((zero, q, zero) if channel == 1 else (zero, zero, q), -1)


def data_terms(branch, train, st, ids):
    d, k = v5.window_states(train, ids)
    B, c = train.B, branch.channel
    sn, sf, v = B.S[d], train.sf[d], B.V[d, k, None]
    x, vin = train.x[d], v3.v_in(train, d, k, st)
    q = active_q(raw_grid(branch, sn, x, vin)[..., 0], c)
    u = raw_grid(branch, sf, x, vin)[..., 1].double()
    zero = torch.zeros_like(v)
    tgt = v5.encode(B.POT[d, k], sn, B.PHI0[d, None], B.PHIL[d, None], v, zero, zero, st)
    field = (v5.scaled_potentials(q, sn, v, zero, st)[c] - tgt[c]).square().mean().float()
    jg = train.jgen[d, None]
    t_ref = (B.JN[d, k] + B.JP[d, k]).mean(-1, keepdim=True) / jg
    current, base = (B.JN[d, k], v10.ell(sf)) if c == 1 else (B.JP[d, k], 1 - v10.ell(sf))
    target_shape = current / jg - base * t_ref
    # The VMP13 shape mean (with reversed sign for holes) cancels in this difference.
    shape = ((v10.bub(sf) * u - target_shape) / st.us_std).square().mean().float()
    return {"field": field, "shape": shape}


def integrate(a, b, sj, profile):
    """Three nodes per smooth segment, in one forward including junction cuts."""
    cross = (a < sj) & (sj < b)
    cut = torch.where(cross, sj, b)
    # Samples are unique and intervals are disjoint within each state.
    extra = cross.int().argmax(1, keepdim=True)
    a, b = torch.cat((a, cut.gather(1, extra)), 1), torch.cat((cut, b.gather(1, extra)), 1)
    half = (b - a) / 2
    nodes, weights = (torch.as_tensor(t, device=a.device, dtype=torch.float64) for t in (GL_X, GL_W))
    s = (((a + b) / 2)[..., None] + half[..., None] * nodes).flatten(1).requires_grad_(True)
    derivative, = torch.autograd.grad(profile(s).sum(), s, create_graph=True)
    area = half * (derivative.reshape(*half.shape, len(GL_X)) * weights).sum(-1)
    return area[:, :-1].scatter_add(1, extra, area[:, -1:])


def physics_rows(branch, train, st, ids, faces, cells, audit=False):
    """One carrier using stored electrostatics and the opposite field on train."""
    d, k = v5.window_states(train, ids)
    B, c = train.B, branch.channel
    sn, sf, v = B.S[d], train.sf[d], B.V[d, k, None]
    phi0, phiL = B.PHI0[d, None], B.PHIL[d, None]
    x, vin = train.x[d], v3.v_in(train, d, k, st)
    pot = list(B.POT[d, k].unbind(-1))
    q_grid = active_q(raw_grid(branch, sn, x, vin)[..., 0], c)
    zero = torch.zeros_like(v)
    pot[c] = v5.decode(q_grid, sn, phi0, phiL, v, zero, zero, st)[c]
    jg = train.jgen[d, None]
    j0 = v6.t_phys(train, d, pot) * jg[:, 0]
    cn, cp = (offset[:, None] for offset in v5.robin5(train, d, j0, j0, v[:, 0]))
    pot[c] = v5.decode(q_grid, sn, phi0, phiL, v, cn, cp, st)[c]
    # Offset and terminal current retain parameter gradients. Sample coordinates
    # are independently constructed in integrate(), after this full-grid solve.
    terminal = v6.t_phys(train, d, pot)[:, None]
    sa = v3.state_args(train, d, k)
    m, gmax = sa["m"], sa["gmax"][:, None]
    R = dd.recombination(m, dd.n_density(m, pot[0], pot[1]), dd.p_density(m, pot[0], pot[2]))
    dx = sa["XD"].diff(dim=-1)
    ave = ((dx[:, :-1] + dx[:, 1:]) / 2).gather(1, cells)
    sign = 1 if c == 1 else -1

    def potential(s):
        q = active_q(raw_grid(branch, s, x, vin)[..., 0], c)
        return v5.decode(q, s, phi0, phiL, v, cn, cp, st)[c]

    def current(f):
        base = v10.ell(f) if c == 1 else 1 - v10.ell(f)
        u = raw_grid(branch, f, x, vin)[..., 1].double()
        return jg * (base * terminal + v10.bub(f) * u)

    sj = train.sj[d, None]
    left, right = sn.gather(1, faces), sn.gather(1, faces + 1)
    dq = integrate(left, right, sj, potential)
    phi = pot[0]
    psi, mu = (m.Chi + m.Nc.log() + phi, m.mn) if c == 1 else (m.Chi + m.Eg - m.Nv.log() + phi, m.mp)
    Q = dd._bernoulli_q(psi.gather(1, faces), psi.gather(1, faces + 1), sign)
    sg_current = current(sf.gather(1, faces)) * dx.gather(1, faces) / (
        mu * Q * torch.exp(sign * pot[c].gather(1, faces)))
    sg_integral = torch.expm1(sign * dq)
    f_left, f_right = sf.gather(1, cells), sf.gather(1, cells + 1)
    dj = integrate(f_left, f_right, sj, current) / ave / gmax
    source = sign * (sa["G"] - R).gather(1, cells + 1) / gmax
    rows = {"sg": sg_integral - sg_current, "cont": dj + source}
    if not audit:
        return rows

    with torch.no_grad():
        j = current(sf)
        Jn, Jp = (j, B.JP[d, k]) if c == 1 else (B.JN[d, k], j)
        canonical = v3.phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=Jn, Jp=Jp, **sa)
        ep_sg = torch.expm1(sign * pot[c].diff(dim=-1).gather(1, faces))
        ep_dj = j.diff(dim=-1).gather(1, cells) / ave / gmax
        return {
            "sg": (rows["sg"], canonical["sg"].chunk(2, -1)[c - 1].gather(1, faces),
                   sg_integral, ep_sg, sg_current, (left + right) / 2 - sj),
            "cont": (rows["cont"], canonical["cont"].chunk(2, -1)[c - 1].gather(1, cells),
                     dj, ep_dj, source, sn.gather(1, cells + 1) - sj),
        }


def batch(tr, gen, spatial, order):
    if len(order) < BATCH:
        order = torch.cat((order, torch.randperm(tr.B.D, generator=gen, device=tr.x.device)))
    samples = [torch.rand((PHYS_DEV * K, n), generator=spatial, device=tr.x.device,
                          dtype=torch.float64).topk(POINTS).indices
               for n in (N - 1, N - 2)]
    return order[:BATCH], samples, order[BATCH:]


def accumulate(branch, train, st, ids, samples, lam, warm, calibrate):
    """Microbatch means sum to the original batch means before clipping."""
    params = list(branch.parameters())
    averages, grads = {}, {}
    for start in range(0, BATCH, CHUNK):
        for group in (DATA, tuple(M)) if start < PHYS_DEV else (DATA,):
            chunk = ids[start:start + CHUNK]
            if group == DATA:
                terms = data_terms(branch, train, st, chunk)
                weight = len(chunk) / len(ids)
            else:
                f, i = (index[start * K:(start + len(chunk)) * K] for index in samples)
                rows = physics_rows(branch, train, st, chunk, f, i)
                terms = {n: torch.log1p(row.square()).mean().float() for n, row in rows.items()}
                del rows
                weight = len(chunk) / PHYS_DEV
            for name, t in terms.items():
                averages[name] = averages.get(name, 0) + t.detach() * weight
            if calibrate:
                for n, g in v10.flat_grads(terms, params).items():
                    grads[n] = grads.get(n, 0) + weight * g
            else:
                sum(weight * lam[n] * M.get(n, 1) * (warm if n in M else 1) * t
                    for n, t in terms.items()).backward()
            del terms, t
    if not torch.stack(list(averages.values())).isfinite().all():
        raise FloatingPointError("Nonfinite carrier batch term")
    norms = {}
    if calibrate:
        norms = {n: float(np.linalg.norm(g)) for n, g in grads.items()}
        if not all(math.isfinite(g) and g > 0 for g in norms.values()):
            raise FloatingPointError(f"Invalid carrier gradient norms {norms}")
        ref = (norms["field"] + norms["shape"]) / 2
        hat = {n: float(np.clip(ref / g, v10.LAM_MIN, v10.LAM_MAX)) for n, g in norms.items()}
        lam = {n: 0.9 * lam[n] + 0.1 * h for n, h in hat.items()} if lam else hat
        gradient = sum(lam[n] * M.get(n, 1) * (warm if n in M else 1) * g for n, g in grads.items())
        flat = torch.as_tensor(gradient, dtype=params[0].dtype, device=params[0].device)
        for p, g in zip(params, flat.split([p.numel() for p in params])):
            p.grad = g.view_as(p)
    clip = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    return lam, norms, averages, clip


@torch.no_grad()
def check_initial_raw(model, val, st):
    maxima = torch.zeros(4, device=val.x.device)
    for d in torch.arange(val.B.D, device=val.x.device).split(CHUNK):
        k = val.idx[d, 6]
        x, vin = val.x[d], v3.v_in(val, d, k, st)
        s = torch.cat((val.B.S[d], val.sf[d]), 1)
        got = raw_grid(model, s, x, vin)
        ref = raw_grid(model.baseline, s, x, vin)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=8e-6)
        maxima = torch.maximum(maxima, (got - ref).abs().amax((0, 1)))
    torch.testing.assert_close(model.voc(val.x), model.baseline.voc(val.x), rtol=0, atol=0)
    return {"raw_max_abs": maxima.tolist(), "raw_rtol": 1e-5, "raw_atol": 8e-6, "vmp_exact": True}


def preflight(model, tr, va, st, fixture, log):
    t0 = time.monotonic()
    groups = [tuple(net.parameters()) for net in (model.baseline, *model.carriers)]
    storage = [{p.untyped_storage().data_ptr() for p in group} for group in groups]
    if (sum(map(len, storage)) != len(set.union(*storage)) or any(p.requires_grad for p in groups[0])
            or not all(p.requires_grad for group in groups[1:] for p in group)):
        raise RuntimeError("Carrier parameters must be disjoint and the baseline frozen")
    initial = check_initial_raw(model, va, st)
    log(f"[preflight] raw and Vmp equivalence {json.dumps(initial)}")

    d, _ = v5.window_states(tr, fixture)
    faces, cells = (torch.arange(n, device=d.device).expand(len(d), -1) for n in (N - 1, N - 2))
    nodes = tr.B.S[d]
    sj = tr.sj[d, None]
    crossings = ((nodes[:, :-1] < sj) & (sj < nodes[:, 1:])).sum(1)
    if not (crossings == 1).all():
        raise RuntimeError("Preflight needs one straddling SG interval per state")
    # Positive and negative controls for the comparison on the actual face grid.
    s, xd = tr.sf[d], tr.B.XD[d]
    dx = xd.diff(dim=-1)
    dy_dx = (dx[:, :-1] + dx[:, 1:]) / 2
    exact = s.square().diff(dim=-1) / dy_dx
    check = integrate(s[:, :-1], s[:, 1:], sj, torch.square) / dy_dx
    torch.testing.assert_close(check, exact, rtol=1e-10, atol=1e-12)
    for wrong in (-exact, exact * dy_dx / s.diff(dim=-1), exact.roll(1, -1)):
        if torch.isclose(check, wrong, rtol=1e-10, atol=1e-12).all():
            raise RuntimeError("Operator fixture failed to distinguish sign, units or indexing")

    # SG is measured in expm1 units. Local scale includes the current term,
    # with a floor for float32 subtraction near zero. Continuity is in Gmax units.
    limits = {"sg": (1e-4, 0.02, 0.15), "cont": (1.0, 0.003, 0.02)}
    operators = {}
    for name, branch in zip(FIELDS, model.carriers):
        audit = physics_rows(branch, tr, st, fixture, faces, cells, audit=True)
        operators[name] = {}
        for term, (row, expected, ad, endpoint, other, distance) in audit.items():
            floor, p95_limit, max_limit = limits[term]
            scale = torch.maximum(endpoint.abs(), other.abs()).clamp_min(floor)
            signed = (ad - endpoint) / scale
            canonical = (row - expected) / scale
            # Both the signed operator and the complete canonical residual must agree.
            err = torch.maximum(signed.abs(), canonical.abs())
            near = distance.abs() <= v13.HALF
            report = {"floor": floor, "p95_limit": p95_limit, "max_limit": max_limit}
            ok = True
            for region, where in (("junction", near), ("bulk", ~near)):
                if not where.any() or not err[where].isfinite().all():
                    raise RuntimeError(f"{name} {term}: invalid {region} operator fixture")
                vals = err[where]
                p95, peak = float(torch.quantile(vals, 0.95)), float(vals.max())
                report[region] = {"count": vals.numel(), "p95_error": p95, "max_error": peak,
                                  "mean_signed_error": float(signed[where].mean()),
                                  "median_scale": float(scale[where].median()),
                                  "max_endpoint_abs": float(endpoint[where].abs().max())}
                ok &= p95 <= p95_limit and peak <= max_limit
            log(f"[preflight] {name} {term} {json.dumps(report)}")
            if not ok:
                raise RuntimeError(f"{name} {term}: integrated AD disagrees with signed dPV endpoints")
            operators[name][term] = report
        del audit
    floor = v11.stored_floor(va, CHUNK)
    log(f"[preflight] canonical residuals on stored dPV validation states {json.dumps(floor)}")

    gen = torch.Generator(device=d.device).manual_seed(SEED)
    spatial = torch.Generator(device=d.device).manual_seed(SEED + 1)
    ids, samples, _ = batch(tr, gen, spatial, d[:0])
    norms, weights = {}, {}
    for name, branch in zip(FIELDS, model.carriers):
        weights[name], norms[name], _, _ = accumulate(branch, tr, st, ids, samples, {}, 0.05, True)
        branch.zero_grad(set_to_none=True)
    log(f"[preflight] full-batch gradient norms {json.dumps(norms)}")
    torch.cuda.synchronize()
    start = time.monotonic()
    for name, branch in zip(FIELDS, model.carriers):
        accumulate(branch, tr, st, ids, samples, weights[name], 0.05, False)
        branch.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    cost = {"elapsed_s": time.monotonic() - t0, "projected_backward_100_steps_s": 100 * (time.monotonic() - start),
            "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
            "batch": BATCH, "physics_devices": PHYS_DEV, "biases": K, "chunk": CHUNK,
            "points_per_operator_state": POINTS, "fixture_uids": [tr.B.uids[i] for i in fixture.tolist()],
            "junction_crossing_sg_intervals_per_carrier": len(d)}
    log(f"[preflight] PASS {json.dumps(cost)}")
    return {"initial": initial, "operators": operators, "stored_floor": floor, "gradient_norms": norms, **cost}


@torch.no_grad()
def evaluate(model, va, st, materials):
    result = v11.evaluate11(model, va, st, CHUNK)
    B = va.B
    values, jv = [], []
    for ids in torch.arange(B.D, device=va.x.device).split(CHUNK):
        d, k = v5.window_states(va, ids)
        pot, _, _, T, _, _ = v6.state6(model, va, d, B.V[d, k], st)
        stored_j = (B.JN[d, k] + B.JP[d, k]).mean(-1)
        jsc = (B.JN[d, 0] + B.JP[d, 0]).mean(-1).abs()
        jv.append((100 * (T * va.jgen[d] - stored_j).abs() / jsc).reshape(-1, K).cpu().numpy())
        ref = B.POT[ids, va.idx[ids, 6], :, 1:]
        error = torch.stack(pot[1:], -1).reshape(-1, K, N, 2)[:, 6] - ref
        sd = ref.std(dim=1, unbiased=False).clamp_min(NRMSE_FLOOR)
        near = ((B.S[ids] - va.sj[ids, None]).abs() <= v13.HALF)[..., None]
        metrics = {}
        for name, mask in (("junction", near), ("bulk", ~near)):
            if not mask.any(1).all():
                raise ValueError(f"Empty {name} validation region")
            rmse = ((error.square() * mask).sum(1) / mask.sum(1)).sqrt()
            metrics[f"{name}_rmse_mV"] = (rmse * (1e3 * v3.VTH)).cpu().numpy()
            metrics[f"{name}_nrmse"] = (rmse / sd).cpu().numpy()
        # Parseval on the linearly detrended error; k>=31, with one Nyquist bin.
        power = np.abs(np.fft.rfft(detrend(error.cpu().numpy(), axis=1), axis=1)[:, 31:]) ** 2
        metrics["hf_rmse_mV"] = (2 * power.sum(1) - power[:, -1]) ** 0.5 * (1e3 * v3.VTH / N)
        values.append(metrics)
    profiles = {name: np.concatenate([v[name] for v in values]) for name in values[0]}
    jv = np.concatenate(jv)
    if not all(np.isfinite(x).all() for x in (*profiles.values(), jv)):
        raise FloatingPointError("Nonfinite held-out errors")

    def summarize(mask):
        return {name: {field: {"median": float(np.median(x[mask, col])),
                               "p90": float(np.percentile(x[mask, col], 90))}
                       for col, field in enumerate(FIELDS)} for name, x in profiles.items()}

    result["profiles_idx6"] = summarize(np.ones(B.D, dtype=bool))
    result["profiles_by_material"] = {str(mat): summarize(materials == mat) for mat in np.unique(materials)}
    result["jv_over_jsc_pct"] = {"mean": float(jv.mean()), "p95": float(np.percentile(jv, 95))}
    return result


def ratios_and_gates(ev, ref):
    ratios, checks = {}, {}
    for label, limit in (("junction", 0.85), ("bulk", 1.05), ("pce", 1.05)):
        if label == "pce":
            pairs = {"pce_mae_pp": (ev["pred"]["mae_pp"], ref["pred"]["mae_pp"])}
        else:
            key = f"{label}_rmse_mV"
            pairs = {f"{label}_{c}": (ev["profiles_idx6"][key][c]["median"], ref["profiles_idx6"][key][c]["median"])
                     for c in FIELDS}
        for name, (value, baseline) in pairs.items():
            ratios[name] = value / baseline if baseline else (1.0 if value == 0 else None)
            checks[name] = value <= limit * baseline and (label != "junction" or baseline > 0)
    junction = [ratios[f"junction_{c}"] for c in FIELDS]
    score = None if None in junction else sum(junction) / 2
    return {"ratios_vs_ref": ratios, "score": score, "gates": checks, "passed": all(checks.values())}


def metric_line(ev):
    p = ev["pred"]
    fields = " | ".join(
        f"{region} mV " + " ".join(f"{c} {x['median']:.4f}/{x['p90']:.4f}"
                                  for c, x in ev["profiles_idx6"][f"{region}_rmse_mV"].items())
        for region in ("junction", "bulk"))
    return (f"PCE MAE {p['mae_pp']:.5f} pp (relative mean {p['rel_mean_pct']:.3f}%) | "
            f"{fields} (median/p90) | J–V/Jsc mean {ev['jv_over_jsc_pct']['mean']:.3f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--baseline", type=Path, default=RESULTS / "VMP13/phys_feat_on_ep1000/best.pt")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    if args.epochs < 300 and not args.preflight_only:
        ap.error("evaluated runs require at least 300 epochs")
    out = (args.out or RESULTS / "VMP18" / f"carrier_context_ep{args.epochs}").expanduser()
    if not args.preflight_only and (out.exists() or out.is_symlink()):
        ap.error(f"output already exists: {out}")
    if not torch.cuda.is_available():
        ap.error("the workstation CUDA device is required")
    torch.manual_seed(SEED)
    root = v10.fixed_root()
    tr, tmat, specs = load_data(root, "train", 1566)
    va, vmat, _ = load_data(root, "val", 195, specs)
    if set(tr.B.uids) & set(va.B.uids):
        raise ValueError("Frozen train and validation UIDs overlap")
    baseline = args.baseline.expanduser().resolve(strict=True)
    model, st = load_reference(baseline, tr)
    fixture = torch.as_tensor(np.unique(tmat, return_index=True)[1], device=tr.x.device)
    if args.preflight_only:
        preflight(model, tr, va, st, fixture, lambda msg: print(msg, flush=True))
        return

    out.mkdir(parents=True, exist_ok=False)
    with (out / "log.txt").open("x", buffering=1) as logfile:
        def log(msg):
            print(msg, flush=True)
            logfile.write(msg + "\n")

        run(model, tr, va, st, vmat, fixture, baseline, args.epochs, out, log)


def run(model, tr, va, st, vmat, fixture, baseline, epochs, out, log):
    steps = math.ceil(epochs * tr.B.D / BATCH)
    eligible = math.ceil(0.4 * steps)
    ref = evaluate(model.baseline, va, st, vmat)
    log(f"[VMP18] reference VMP13 step {REF_STEP} | {metric_line(ref)}")
    meta = {"baseline": str(baseline), "baseline_step": REF_STEP,
            "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(), "split_sha256": SPLIT_SHA,
            "train_devices": tr.B.D, "val_devices": va.B.D, "epochs": epochs, "steps_per_carrier": steps,
            "eligible_step": eligible, "seed": SEED, "spatial_seed": SEED + 1, "batch": BATCH,
            "physics_devices": PHYS_DEV, "microbatch": CHUNK, "points_per_operator_state": POINTS,
            "quadrature_nodes_per_segment": len(GL_X), "m": M, "calibrate_every": CAL_EVERY,
            "lambda_bounds": [v10.LAM_MIN, v10.LAM_MAX], "lambda_ema": 0.1, "lr": LR,
            "min_lr": LR * LR_RATIO, "warmup_steps": WARM, "nrmse_floor_kT": NRMSE_FLOOR}
    log(f"[VMP18] {json.dumps(meta)}")
    checks = preflight(model, tr, va, st, fixture, log)
    ev0 = evaluate(model, va, st, vmat)
    history = {"meta": meta, "reference": ref, "preflight": checks,
               "hist": [{"step": 0, "val": ev0, **ratios_and_gates(ev0, ref)}]}
    log(f"[VMP18] 0/{steps} | {metric_line(ev0)}")
    device = tr.x.device
    gen = torch.Generator(device=device).manual_seed(SEED)
    spatial = torch.Generator(device=device).manual_seed(SEED + 1)
    optimizers = [torch.optim.Adam(branch.parameters(), lr=LR) for branch in model.carriers]

    def schedule(i):
        # Adam updates are indexed 0 .. steps-1; the last update uses the min LR.
        return min(1.0, (i + 1) / WARM) * (
            LR_RATIO + (1 - LR_RATIO) * 0.5 * (1 + math.cos(math.pi * min(i, steps - 1) / (steps - 1))))

    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, schedule) for opt in optimizers]
    order = torch.empty(0, dtype=torch.long, device=device)
    lam, batch_stats, calibration = {}, {}, []
    best, best_score = None, math.inf
    torch.cuda.reset_peak_memory_stats()
    t0 = interval_start = time.monotonic()
    previous_eval = 0

    def save(name, record):
        torch.save({"model": model.state_dict(), "stats": vars(st), "step": record["step"],
                    "val": record["val"], "evidence": record, "meta": meta}, out / f"{name}.pt")

    for step in range(1, steps + 1):
        model.carriers.train()
        ids, samples, order = batch(tr, gen, spatial, order)
        warm = min(1.0, 0.05 + 0.95 * (step - 1) / WARM)
        cal = (step - 1) % CAL_EVERY == 0
        norms = {}
        for name, branch, opt, sched in zip(FIELDS, model.carriers, optimizers, schedulers):
            opt.zero_grad(set_to_none=True)
            lr = opt.param_groups[0]["lr"]
            lam[name], norms[name], terms, clip = accumulate(branch, tr, st, ids, samples, lam.get(name), warm, cal)
            opt.step()
            sched.step()
            if step % EVAL_EVERY == 0 or step == steps:
                batch_stats[name] = {"lr": lr, "physics_warm": warm, "lambda": lam[name], "clip_norm": float(clip),
                                     "terms": {n: float(t) for n, t in terms.items()}}
        if cal:
            calibration.append({"step": step, "norms": norms, "lambda": lam.copy()})
        if step % EVAL_EVERY == 0 or step == steps:
            torch.cuda.synchronize()
            seconds_per_100 = 100 * (time.monotonic() - interval_start) / (step - previous_eval)
            model.eval()
            ev = evaluate(model, va, st, vmat)
            record = {"step": step, "val": ev, "batch": batch_stats.copy(), "calibration": calibration,
                      "elapsed_s": time.monotonic() - t0, "training_s_per_100_steps": seconds_per_100,
                      "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
                      "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20, **ratios_and_gates(ev, ref)}
            score = math.inf if record["score"] is None else record["score"]
            improved = step >= eligible and (best is None or score < best_score)
            if improved:
                best, best_score = record, score
                save("best", record)
            history["hist"].append(record)
            (out / "history.json").write_text(json.dumps(history, indent=1, allow_nan=False) + "\n")
            log(f"[VMP18] {step}/{steps} | {metric_line(ev)} | ratios {json.dumps(record['ratios_vs_ref'])} | "
                f"{seconds_per_100:.1f} s/100 steps | peak {record['peak_reserved_MiB']:.0f} MiB reserved"
                + (" | best" if improved else ""))
            calibration = []
            previous_eval, interval_start = step, time.monotonic()

    save("last", record)
    uid_errors = {"uid": va.B.uids, "material": vmat.tolist(),
                  "reference": per_device(model.baseline, va, st, CHUNK),
                  "last": per_device(model, va, st, CHUNK)}
    if best["step"] != record["step"]:
        ck = torch.load(out / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
    uid_errors["best"] = per_device(model, va, st, CHUNK)
    final = {"meta": meta, "reference": ref, "preflight": checks, "best": best, "last": record,
             "per_device": uid_errors}
    (out / "final.json").write_text(json.dumps(final, indent=1, allow_nan=False) + "\n")
    for label, row in (("best", best), ("last", record)):
        log(f"[VMP18] {label} step {row['step']} | {'PASS' if row['passed'] else 'FAIL'} "
            f"{json.dumps(row['gates'])} | {metric_line(row['val'])}")
    log("[VMP18] DONE")


if __name__ == "__main__":
    main()
