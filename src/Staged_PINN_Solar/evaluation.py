"""Evaluation of a trained state network (proposal r19: Eq. 20 terminal current, Eq. 48 residuals unscaled).

* `validate`: per-epoch validation over cohorts pooled as one set: MSE of the five outputs on the MPP window
  (phi in kT^2, currents in (mA/cm^2)^2), the Eq. 48 residuals with tau = 1 on every admitted node and face of the
  window states (median, p95, RMSE), and the full-curve PCE error (predicted T J_gen at every stored voltage against
  the stored mean of J_n + J_p, through dPV's J-V summary).
* `evaluate_set`, `window_fom`, `curves`: the per-device measures of the E14 evaluation (full curve, MPP window and the
  per-voltage T, G and R integrals).

Residuals are reported as the r19 Eq. 48 forms without tau: Poisson over q*, continuity over G_max, transport as the
current error in units of J_gen. The admitted points are Section 11's (contact nodes, junction nodes j-1..j+2 and
junction faces j-2..j+2 excluded).
"""

from __future__ import annotations

import numpy as np
import torch

from . import dpv_discrete as dd
from . import pce
from . import physics_r19 as P19
from .dpv_set import N, DeviceSet
from .sampling import junction_nodes
from .scaling import Scales
from .state_decoder import DecoderScales, context, evaluate_at, fields_and_refs

__provenance__ = {
    "revision": "research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r20.md",
    "sections": ["10", "11"],
    "equations": ["20", "48"],
    "invariants": [
        "full_curve_pce_compares_terminal_current_at_every_stored_voltage",
        "validation_residuals_are_eq48_without_tau",
        "validation_pools_cohorts_as_one_set",
    ],
}

CHANNELS = ("phi", "phi_n", "phi_p", "Jn", "Jp")
SC = Scales()
J0, VTH = SC.J0, SC.V_th
VTH_MV = 1000 * VTH
CHUNK, CURVE_CHUNK = 24, 96
FOM = ("pce_pp", "pmax_Wm2", "vmp_mV", "voc_mV", "jsc_mAcm2", "ff_pct")
CURVES = ("T", "T_ref", "IG", "IR_pred", "IR_true")


def window_residuals(model, data: DeviceSet, st: DecoderScales, d, k):
    """Eq. 48 residuals with tau = 1 at every node / face of states (d, k), with Section 11's admitted-point masks."""
    B = data.B
    ctx = context(model, data, st, d, k)

    def at(s):
        pot, (jn, jp) = evaluate_at(model, data, st, d, s, ctx)
        return pot[0], pot[1], pot[2], jn, jp

    L = data.length[d].double()
    s_n = B.S[d].double().clone().requires_grad_()
    s_f = data.sf[d].double().clone().requires_grad_()
    r = P19.residuals(at, s_n, s_f, L, data.material(d), B.G[d].double(), B.ND[d].double(),
                      B.GMAX[d].double()[:, None], data.jgen[d].double()[:, None], taus=(1.0, 1.0, 1.0),
                      create_graph=False)
    jl, _ = junction_nodes(data, d)
    i = torch.arange(N, device=d.device)[None]
    nodes = (P19.node_mask(i, jl) & (i <= N - 2)).expand(len(d), -1)
    faces = P19.face_mask(torch.arange(N - 1, device=d.device)[None], jl).expand(len(d), -1)
    return {key: (v.detach(), nodes if key.startswith(("poisson", "continuidad")) else faces) for key, v in r.items()}


@torch.no_grad()
def terminal_curves(model, data: DeviceSet, st: DecoderScales):
    """Predicted T J_gen and stored mean(J_n + J_p), A/cm^2, [D, Vmax] (NaN outside the stored voltages)."""
    B = data.B
    d_all, k_all = B.VM.nonzero(as_tuple=True)
    pred = np.full(tuple(B.VM.shape), np.nan); ref = np.full_like(pred, np.nan)
    for d, k in zip(d_all.split(CURVE_CHUNK), k_all.split(CURVE_CHUNK)):
        ctx = context(model, data, st, d, k)
        pred[d.cpu().numpy(), k.cpu().numpy()] = (ctx.T[:, 0] * data.jgen[d] * J0).cpu().numpy()
        ref[d.cpu().numpy(), k.cpu().numpy()] = ((B.JN[d, k] + B.JP[d, k]).double().mean(1) * J0).cpu().numpy()
    return pred, ref


def validate_raw(model, data: DeviceSet, st: DecoderScales) -> dict:
    """Sums and per-device errors of one cohort, so that cohorts pool exactly."""
    sq = dict.fromkeys(CHANNELS, 0.); cnt = dict.fromkeys(CHANNELS, 0); phys = {}
    for r_ in torch.arange(len(data.d), device=data.d.device).split(CHUNK):
        d, k = data.d[r_], data.k[r_]
        with torch.no_grad():
            _, pred, ref = fields_and_refs(model, data, st, d, k)
            jg = data.jgen[d].double()[:, None]
            for c, a, b in zip(CHANNELS, pred, ref):
                e = (a - b) * (jg * J0 * 1000 if c.startswith("J") else 1)
                sq[c] += float(e.square().sum()); cnt[c] += e.numel()
        for key, (rr, msk) in window_residuals(model, data, st, d, k).items():
            phys.setdefault(key, []).append(rr[msk].abs().cpu().numpy())
    pred, ref = terminal_curves(model, data, st)
    pce_pp, pce_rel, vmp_mv = [], [], []
    for i, count in enumerate(data.count):
        v = data.volts[i, :count]
        a = pce.jv_summary(v, pred[i, :count], data.p_in[i]); t = pce.jv_summary(v, ref[i, :count], data.p_in[i])
        pce_pp.append(100 * abs(a["pce"] - t["pce"])); pce_rel.append(100 * abs(a["pce"] - t["pce"]) / abs(t["pce"]))
        vmp_mv.append(1000 * abs(a["vmax"] - t["vmax"]))
    return {"sq": sq, "cnt": cnt, "phys": {k_: np.concatenate(v) for k_, v in phys.items()},
            "pce_pp": np.asarray(pce_pp), "pce_rel": np.asarray(pce_rel), "vmp_mv": np.asarray(vmp_mv)}


def summarise(raws) -> dict:
    sq = {c: sum(r["sq"][c] for r in raws) for c in CHANNELS}
    cnt = {c: sum(r["cnt"][c] for r in raws) for c in CHANNELS}
    phys = {k_: np.concatenate([r["phys"][k_] for r in raws]) for k_ in raws[0]["phys"]}
    pp, rel, vmp = (np.concatenate([r[n] for r in raws]) for n in ("pce_pp", "pce_rel", "vmp_mv"))
    return {"mse": {c: sq[c] / cnt[c] for c in CHANNELS},
            "phys": {k_: {"median": float(np.median(v)), "p95": float(np.quantile(v, .95)),
                          "rmse": float(np.sqrt(np.mean(v ** 2)))} for k_, v in phys.items()},
            "pce": {"devices": int(len(pp)), "PCE_MAE_pp": float(pp.mean()), "PCE_p95_pp": float(np.quantile(pp, .95)),
                    "PCE_rel_mean_pct": float(rel.mean()), "PCE_rel_p95_pct": float(np.quantile(rel, .95)),
                    "PCE_rel_max_pct": float(rel.max()), "within_1pct": int((rel <= 1).sum()),
                    "Vmp_MAE_mV": float(np.nanmean(vmp))}}


def validate(model, cohorts, st: DecoderScales) -> dict:
    """{'val<devices>': summary} over the cohorts pooled as one set (eval mode, restored to train mode)."""
    model.eval()
    raws = [validate_raw(model, data, st) for data in cohorts]
    model.train()
    return {f"val{sum(data.B.D for data in cohorts)}": summarise(raws)}


def fom(volts, j_acm2, pin) -> dict:
    r = pce.jv_summary(volts, j_acm2, pin)
    return {"pce_pp": 100 * r["pce"], "pmax_Wm2": r["pmax"], "vmp_mV": 1000 * r["vmax"], "voc_mV": 1000 * r["voc"],
            "jsc_mAcm2": 0.1 * r["jsc"], "ff_pct": 100 * r["ff"]}


def evaluate_set(model, data: DeviceSet, st: DecoderScales):
    """Per-device errors (outputs, residual p95, full-curve J-V and figures of merit) and the pooled values."""
    D = data.B.D
    out_abs = {c: [[] for _ in range(D)] for c in CHANNELS}
    phys, phys_dev = {}, {}
    for r_ in torch.arange(len(data.d), device=data.d.device).split(CHUNK):
        d, k = data.d[r_], data.k[r_]
        with torch.no_grad():
            _, pred, ref = fields_and_refs(model, data, st, d, k)
            jg = data.jgen[d].double()[:, None]
            for c, a, b in zip(CHANNELS, pred, ref):
                e = ((a - b) * (jg * J0 * 1000 if c.startswith("J") else VTH_MV)).abs().cpu().numpy()
                for row, dev in zip(e, d.cpu().numpy()):
                    out_abs[c][dev].append(row)
        for key, (rr, msk) in window_residuals(model, data, st, d, k).items():
            a = rr.abs().cpu().numpy(); m = msk.cpu().numpy()
            phys.setdefault(key, []).append(a[m])
            for row, mrow, dev in zip(a, m, d.cpu().numpy()):
                phys_dev.setdefault(key, [[] for _ in range(D)])[dev].append(row[mrow])
    pred, ref = terminal_curves(model, data, st)
    dev = {f"out_{c}_{s}": np.array([f(np.concatenate(out_abs[c][i])) for i in range(D)])
           for c in CHANNELS for s, f in (("mae", np.mean), ("mse", lambda x: np.mean(x ** 2)))}
    for key, rows in phys_dev.items():
        dev[f"p95dev_{key}"] = np.array([np.quantile(np.concatenate(r), .95) for r in rows])
    jv_err, fom_p, fom_t = [], {f: [] for f in FOM}, {f: [] for f in FOM}
    for i, count in enumerate(data.count):
        v = data.volts[i, :count]
        jv_err.append(1000 * (pred[i, :count] - ref[i, :count]))
        a, t = fom(v, pred[i, :count], data.p_in[i]), fom(v, ref[i, :count], data.p_in[i])
        for f in FOM:
            fom_p[f].append(a[f]); fom_t[f].append(t[f])
    dev["jv_mae"] = np.array([np.abs(e).mean() for e in jv_err])
    dev["jv_mse"] = np.array([(e ** 2).mean() for e in jv_err])
    for f in FOM:
        dev[f"pred_{f}"] = np.asarray(fom_p[f]); dev[f"true_{f}"] = np.asarray(fom_t[f])
    pooled = {"phys": {k_: np.concatenate(v) for k_, v in phys.items()},
              "out": {c: np.concatenate([np.concatenate(r) for r in out_abs[c]]) for c in CHANNELS},
              "jv": np.concatenate(jv_err)}
    return dev, pooled


def window_power(volts, current_acm2, p_in):
    if not np.isfinite(current_acm2).all():
        raise FloatingPointError("nonfinite terminal current on the evaluation window")
    power = np.array([pce.calc_pmax(v, j * 1e4)[0] for v, j in zip(volts, current_acm2)])
    if not np.isfinite(power).all():
        raise FloatingPointError("nonfinite maximum power on the evaluation window")
    return power, power / p_in


def window_fom(model, data: DeviceSet, st: DecoderScales) -> dict:
    """PCE and V_mp read on the nine-voltage MPP window only, predicted and stored."""
    B, D = data.B, data.B.D
    T = np.zeros(tuple(data.idx.shape)); Tr = np.zeros_like(T)
    with torch.no_grad():
        for r_ in torch.arange(len(data.d), device=data.d.device).split(CURVE_CHUNK):
            d, k = data.d[r_], data.k[r_]
            ctx = context(model, data, st, d, k)
            j = r_.cpu().numpy()
            T.flat[j] = (ctx.T[:, 0] * data.jgen[d] * J0).cpu().numpy()
            Tr.flat[j] = ((B.JN[d, k] + B.JP[d, k]).double().mean(1) * J0).cpu().numpy()
    volts = (B.V[torch.arange(D, device=data.idx.device)[:, None], data.idx] * VTH).cpu().numpy()
    p_in = np.asarray(data.p_in, dtype=float)
    _, pce_p = window_power(volts, T, p_in)
    _, pce_t = window_power(volts, Tr, p_in)
    vmp_p = volts[np.arange(D), (volts * T).argmax(1)]; vmp_t = volts[np.arange(D), (volts * Tr).argmax(1)]
    return {"pce_w_pred_pp": 100 * pce_p, "pce_w_true_pp": 100 * pce_t, "vmp_w_pred_mV": 1000 * vmp_p,
            "vmp_w_true_mV": 1000 * vmp_t, "jv_w_mae": (1000 * np.abs(T - Tr)).mean(1)}


def _ave_dx(xd):
    dx = xd[:, 1:] - xd[:, :-1]
    return (dx[:, :-1] + dx[:, 1:]) / 2


@torch.no_grad()
def state_terms(model, data: DeviceSet, st: DecoderScales, d, k) -> dict:
    """T, T_ref and the G and R integrals (predicted and stored state) over J_gen at states (d, k)."""
    B = data.B
    ctx = context(model, data, st, d, k)
    m = data.material(d)
    w = _ave_dx(B.XD[d])
    jg = data.jgen[d]
    pot = [p.double() for p in ctx.pot]
    true = [B.POT[d, k, :, c].double() for c in range(3)]
    Rp = dd.recombination(m, dd.n_density(m, pot[0], pot[1]), dd.p_density(m, pot[0], pot[2]))
    Rt = dd.recombination(m, dd.n_density(m, true[0], true[1]), dd.p_density(m, true[0], true[2]))
    out = {"T": ctx.T[:, 0], "T_ref": (B.JN[d, k] + B.JP[d, k]).double().mean(1) / jg,
           "IG": (w * B.G[d][:, 1:-1]).sum(-1) / jg, "IR_pred": (w * Rp[:, 1:-1]).sum(-1) / jg,
           "IR_true": (w * Rt[:, 1:-1]).sum(-1) / jg}
    return {c: v.double().cpu().numpy() for c, v in out.items()}


def curves(model, data: DeviceSet, st: DecoderScales) -> dict:
    """The per-voltage terms over every stored voltage, [D, Vmax] (NaN outside the stored voltages)."""
    B = data.B
    out = {c: np.full(tuple(B.VM.shape), np.nan) for c in CURVES}
    d_all, k_all = B.VM.nonzero(as_tuple=True)
    for dc, kc in zip(d_all.split(CURVE_CHUNK), k_all.split(CURVE_CHUNK)):
        r = state_terms(model, data, st, dc, kc)
        di, ki = dc.cpu().numpy(), kc.cpu().numpy()
        for c in CURVES:
            out[c][di, ki] = r[c]
    return out
