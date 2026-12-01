"""VMP23 pilot: node + face sampling, stored deltapv derivative labels, Robin contacts in the loss (operator, 2026-11-28).

Spec: odd/tasks/vmp23-muestreo-derivadas.md (S2-S13, L9-L14). From scratch, no previous network.

Network: Net13 (VMP22 inputs: s - s_j, 2|s - s_j| - 1, tanh((s - s_j)/0.03); every input in [-1, 1]), width 384,
depth 4, FIVE raw outputs q = (q_phi, q_n, q_p, q_Jn, q_Jp). Decoder (hard constraints only, no T, no Robin offsets):
  phi   = line(s) + A_phi 4 s (1 - s) q_phi                  phi(0) = phi0, phi(L) = phiL + V exactly
  phi_n = a sinh(sig_n Zn tanh(q_n / Zn))                    free at both contacts
  phi_p = -V + a sinh(sig_p b tanh(q_p / b))                 free at both contacts, phi_p <= 0
  Jn    = Jgen (s_last - s) / (s_last - s_first) q_Jn        Jn(last face) = 0 exactly
  Jp    = Jgen (s - s_first) / (s_last - s_first) q_Jp       Jp(first face) = 0 exactly
Every loss quantity is O(1) with train statistics: z_phi = (phi - line)/A_phi, z_n = asinh(phi_n/a)/sig_n,
z_p = asinh((phi_p + V)/a)/sig_p, currents (J/Jgen)/std, derivative labels / std.

Sampling (redrawn at every step, per state): 200 indices i in 0..N-2; the 5 first and 5 last indices are always
kept (contacts); of the other 190, 50 % in the transition zone (|phi'| >= 1 % max, contiguous hull with the
junction) and 25 % on each side, uniform without replacement (unused quota passes to the other regions).
Index i gives node x_i (point values, phi'') and face x_{i+1/2} (phi_n', phi_p', Jn, Jp); node N-1 is added for
the right Robin row.

Loss (fixed weights): 10 * [5 data terms + 3 derivative terms] (MSE in the normalised spaces)
  + log1p((r_Robin_n / tau_n)^2) + log1p((r_Robin_p / tau_p)^2)
  r_Robin_n = Jn(first face) - Snl (n(x=0) - neq(0)),  r_Robin_p = Jp(last face) - Spr (p(x=L) - peq(L)).
Derivative labels from ~/smindiola/data/base_fixed/base_fixed_{split}_derivadas.h5 (face slopes of phi_n, phi_p,
node phi'' on the 500-node grid); the face crossing the junction and the phi'' of the two junction nodes are
masked. The five physics residuals are NOT in the loss; validation reports them as RMSE / tau (x base).

Batch: 64 random (device, voltage) MPP-window states per step, reshuffled every epoch; Adam lr 1e-4, VMP22 warmup
+ cosine, clip 1. Validation every epoch on val (full grid): residual RMSE / tau, Robin RMSE / tau, RMSE of the 8
supervised outputs in the normalised space, PCE from the predicted full J-V curve (face mean of Jn + Jp).
"""
from __future__ import annotations

import argparse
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluar_N as E  # noqa: E402

pilot = E.pilot
v20, v18, v13, v10, v6, v3, dd = pilot.v20, pilot.v18, pilot.v13, pilot.v10, pilot.v6, pilot.v3, pilot.dd
from cpts import data_m  # noqa: E402

N = 500
SAMPLES, CONTACT_EACH, CENTRE = 200, 5, 0.5
BATCH, LR, EPOCHS = 64, 1e-4, 50
DATA_WEIGHT = 10
VAL_CHUNK = 24
SUPERVISED = ("phi", "phi_n", "phi_p", "Jn", "Jp", "d_phi_n", "d_phi_p", "dd_phi")
RESIDUALS = ("poisson", "continuidad_n", "continuidad_p", "transporte_n", "transporte_p")
ROBIN = ("robin_n", "robin_p")


# ----------------------------------------------------------------------------------------------- reference scales
def read_tau():
    t = json.loads((HERE / "resultados_tau.json").read_text())["splits"]["train"]["all"]["no_junction_2"]
    f = json.loads((HERE / "resultados_tau_caras.json").read_text())["splits"]["train"]["no_junction_5faces"]
    c = json.loads((HERE / "resultados_tau_contacto.json").read_text())["splits"]["train"]["face"]
    tau = {"poisson": t["poisson"]["max"], "continuidad_n": t["continuidad_n"]["max"],
           "continuidad_p": t["continuidad_p"]["max"], "transporte_n": f["transporte_n_geo"]["max"],
           "transporte_p": f["transporte_p_geo"]["max"], "robin_n": c["robin_n"]["tau_max"],
           "robin_p": c["robin_p"]["tau_max"]}
    if not all(math.isfinite(v) and v > 0 for v in tau.values()):
        raise ValueError(f"tau inválido: {tau}")
    return tau


# ---------------------------------------------------------------------------------------------------------- model
class Net23(v13.Net13):
    """Net13 inputs and size, five raw outputs."""

    def __init__(self, n_x, width=384, depth=4):
        super().__init__(n_x, width, depth)
        self.profile = v13.v4.mlp(n_x - 1 + 2 + 3, width, depth, 5)


def decode(q, s, c):
    q = q.double()
    line = c.phi0 + (c.phiL + c.v - c.phi0) * s
    z_phi = 4 * s * (1 - s) * q[..., 0]
    zn = c.st.Zn * torch.tanh(q[..., 1] / c.st.Zn)
    bound = torch.where(q[..., 2] >= 0, torch.asinh(c.v.clamp_min(1e-6) / c.st.a) / c.st.sig_p,
                        torch.full_like(c.v, c.st.Zp_neg))
    zp = bound * torch.tanh(q[..., 2] / bound)
    phi = line + c.st.A_phi * z_phi
    phin = c.st.a * torch.sinh(c.st.sig_n * zn)
    phip = -c.v + c.st.a * torch.sinh(c.st.sig_p * zp)
    span = c.sfL - c.sf0
    jn = c.jg * (c.sfL - s) / span * q[..., 3]
    jp = c.jg * (s - c.sf0) / span * q[..., 4]
    return SimpleNamespace(phi=phi, phin=phin, phip=phip, jn=jn, jp=jp, z_phi=z_phi, zn=zn, zp=zp, line=line)


def ctx_of(data, st, d, k):
    B = data.B
    v = B.V[d, k][:, None].double()
    m, _, _ = v6.cell(data, d)
    return SimpleNamespace(st=st, m=m, phi0=B.PHI0[d][:, None].double(), phiL=B.PHIL[d][:, None].double(), v=v,
                           vin=(B.V[d, k] * v3.VTH / st.v_max).float(), jg=data.jgen[d][:, None].double(),
                           sf0=data.sf[d, :1].double(), sfL=data.sf[d, -1:].double(),
                           length=data.length[d].double(), d=d, k=k)


def forward(model, data, c, s):
    q = v18.raw_grid(model, s, data.x[c.d], c.vin)
    return decode(q, s, c)


def grad(y, s, c, graph):
    return torch.autograd.grad(y.sum(), s, create_graph=graph, retain_graph=True)[0] / c.length


# ------------------------------------------------------------------------------------------------- window tables
def load_window(data, refs, split, root, st=None):
    """Per MPP-window state r (rows of data.d, data.k): cached labels, junction node, transition zone."""
    B = data.B
    path = root / f"base_fixed_{split}_derivadas.h5"
    d_np, k_np = data.d.cpu().numpy(), data.k.cpu().numpy()
    dn = np.empty((len(d_np), N - 1)); dp = np.empty_like(dn); ddp = np.empty((len(d_np), N))
    with h5py.File(path, "r") as f:
        if f.attrs["split"] != split or f.attrs["split_sha256"] != v18.SPLIT_SHA:
            raise ValueError(f"Caché de derivadas inesperada: {path}")
        for i, ref in enumerate(refs):
            rows = np.nonzero(d_np == i)[0]
            g = f[ref.uid]
            if g["d_phi_n"].shape != (B.POT.shape[1], N - 1):
                raise ValueError(f"Forma inesperada en la caché para {ref.uid}")
            ks = k_np[rows]
            dn[rows] = g["d_phi_n"][()][ks]; dp[rows] = g["d_phi_p"][()][ks]; ddp[rows] = g["dd_phi"][()][ks]
    dev = data.x.device
    W = SimpleNamespace(dn=torch.as_tensor(dn, device=dev), dp=torch.as_tensor(dp, device=dev),
                        dd=torch.as_tensor(ddp, device=dev), sha=hashlib.sha256(path.read_bytes()).hexdigest())
    jl, _ = E.junction_nodes(data, data.d)
    W.jl = jl
    lo = np.empty(len(d_np), dtype=np.int64); hi = np.empty_like(lo)
    jln = jl.cpu().numpy()
    for rows in np.array_split(np.arange(len(d_np)), max(1, len(d_np) // 400)):
        t = torch.as_tensor(rows, device=dev)
        dphi = E.labels(data, data.d[t], data.k[t])["d_phi"].cpu().numpy()
        for j, r in enumerate(rows):
            lo[r], hi[r] = E.zone_hull(dphi[j], jln[r], jln[r] + 1, E.ALPHA)
    W.lo, W.hi = torch.as_tensor(lo, device=dev), torch.as_tensor(hi, device=dev)
    for name in ("dn", "dp", "dd"):
        if not bool(getattr(W, name)[:, 1:-1].isfinite().all()):
            raise ValueError(f"Etiqueta {name} no finita en la ventana de {split}")
    return W


def draw(W, rows, gen):
    """[M, SAMPLES] sorted indices in 0..N-2, contacts always included, 50/25/25 importance split."""
    M, F = len(rows), N - 1
    idx = torch.arange(F, device=rows.device)[None]
    contact = (idx < CONTACT_EACH) | (idx >= F - CONTACT_EACH)
    lo, hi = W.lo[rows, None], W.hi[rows, None]
    zone = (idx >= lo) & (idx <= hi) & ~contact
    left, right = (idx < lo) & ~contact, (idx > hi) & ~contact
    free = SAMPLES - 2 * CONTACT_EACH
    nz, nl, nr = zone.sum(1), left.sum(1), right.sum(1)
    qz = torch.clamp(torch.full_like(nz, round(CENTRE * free)), max=nz)
    rest = free - qz
    ql = torch.minimum(nl, rest // 2)
    qr = torch.minimum(nr, rest - ql)
    ql = torch.minimum(nl, rest - qr)
    qz = torch.minimum(nz, free - ql - qr)  # sides too small: their unused quota goes back to the zone
    key = torch.rand(M, F, device=rows.device, generator=gen)
    sel = contact.expand(M, -1).clone()
    for mask, quota in ((zone, qz), (left, ql), (right, qr)):
        rank = torch.where(mask, key, torch.full_like(key, 2.)).argsort(1).argsort(1)
        sel |= mask & (rank < quota[:, None])
    if not bool((sel.sum(1) == SAMPLES).all()):
        raise RuntimeError("El muestreo no produjo 200 índices por estado")
    return sel.nonzero()[:, 1].view(M, SAMPLES)


# ------------------------------------------------------------------------------------------------- normalisation
@torch.no_grad()
def norm_stats(train, W):
    B, d, k = train.B, train.d, train.k
    jg = train.jgen[d][:, None]
    F = torch.arange(N - 1, device=d.device)[None]
    good_f = F != W.jl[:, None]
    nodes = torch.arange(N, device=d.device)[None]
    good_n = (nodes != W.jl[:, None]) & (nodes != W.jl[:, None] + 1) & W.dd.isfinite()
    return {"Jn": float((B.JN[d, k] / jg).std()), "Jp": float((B.JP[d, k] / jg).std()),
            "d_phi_n": float(W.dn[good_f.expand_as(W.dn)].std()), "d_phi_p": float(W.dp[good_f.expand_as(W.dp)].std()),
            "dd_phi": float(W.dd[good_n.expand_as(W.dd)].std())}


@torch.no_grad()
def target_std(train, st):
    B, d, k = train.B, train.d, train.k
    pot, s = B.POT[d, k].double(), B.S[d].double()
    v = B.V[d, k][:, None].double()
    line = B.PHI0[d][:, None] + (B.PHIL[d][:, None] + v - B.PHI0[d][:, None]) * s
    return {"phi": float(((pot[..., 0] - line) / st.A_phi).std()),
            "phi_n": float((torch.asinh(pot[..., 1] / st.a) / st.sig_n).std()),
            "phi_p": float((torch.asinh((pot[..., 2] + v) / st.a) / st.sig_p).std())}


# ------------------------------------------------------------------------------------------------------- one pass
def evaluate(model, data, W, st, ns, rows, nodes, faces, graph):
    """Supervised errors (squared, normalised, masked) and Robin rows; nodes/faces [M, *] grid indices."""
    B = data.B
    d, k = data.d[rows], data.k[rows]
    c = ctx_of(data, st, d, k)
    s_n = B.S[d].double().gather(1, nodes).detach().requires_grad_()
    s_f = data.sf[d].double().gather(1, faces).detach().requires_grad_()
    a, b = forward(model, data, c, s_n), forward(model, data, c, s_f)
    dphi = grad(a.phi, s_n, c, True)
    ddphi = grad(dphi, s_n, c, graph)
    dn_f, dp_f = grad(b.phin, s_f, c, graph), grad(b.phip, s_f, c, graph)
    pot = B.POT[d, k].double().gather(1, nodes[..., None].expand(-1, -1, 3))
    jl = W.jl[rows, None]
    good_f = faces != jl
    good_n = (nodes != jl) & (nodes != jl + 1)
    lab_dd = W.dd[rows].gather(1, nodes)
    good_n = good_n & lab_dd.isfinite()
    err = {
        "phi": (a.z_phi - (pot[..., 0] - a.line.detach()) / st.A_phi).square(),
        "phi_n": (a.zn - torch.asinh(pot[..., 1] / st.a) / st.sig_n).square(),
        "phi_p": (a.zp - torch.asinh((pot[..., 2] + c.v) / st.a) / st.sig_p).square(),
        "Jn": ((b.jn - B.JN[d, k].double().gather(1, faces)) / c.jg / ns["Jn"]).square(),
        "Jp": ((b.jp - B.JP[d, k].double().gather(1, faces)) / c.jg / ns["Jp"]).square(),
        "d_phi_n": ((dn_f - W.dn[rows].gather(1, faces)) / ns["d_phi_n"]).square()[good_f],
        "d_phi_p": ((dp_f - W.dp[rows].gather(1, faces)) / ns["d_phi_p"]).square()[good_f],
        "dd_phi": ((ddphi - lab_dd.nan_to_num(0)) / ns["dd_phi"]).square()[good_n],
    }
    # Robin rows: node 0 with the first face, node N-1 with the last face (deltapv bcond).
    if not (bool((nodes[:, 0] == 0).all()) and bool((nodes[:, -1] == N - 1).all())
            and bool((faces[:, 0] == 0).all()) and bool((faces[:, -1] == N - 2).all())):
        raise RuntimeError("Faltan los nodos o caras de contacto")
    n0 = dd.n_density(c.m, a.phi[:, :1], a.phin[:, :1])
    pL = dd.p_density(c.m, a.phi[:, -1:], a.phip[:, -1:])
    neq = dd.n_density(c.m, c.phi0, torch.zeros_like(c.v))
    peq = dd.p_density(c.m, c.phiL + c.v, -c.v)
    robin = {"robin_n": (b.jn[:, :1] - B.Snl * (n0 - neq))[:, 0],
             "robin_p": (b.jp[:, -1:] - B.Spr * (pL - peq))[:, 0]}
    return SimpleNamespace(err=err, robin=robin, a=a, b=b, c=c, s_n=s_n, s_f=s_f, ddphi=ddphi, dn_f=dn_f, dp_f=dp_f)


def train_step(model, train, W, st, ns, tau, rows, gen):
    idx = draw(W, rows, gen)
    nodes = torch.cat((idx, torch.full_like(idx[:, :1], N - 1)), 1)
    out = evaluate(model, train, W, st, ns, rows, nodes, idx, True)
    terms = {key: e.mean() for key, e in out.err.items()}
    for key in ROBIN:
        terms[key] = torch.log1p((out.robin[key] / tau[key]).square()).mean()
    loss = DATA_WEIGHT * sum(terms[key] for key in SUPERVISED) + sum(terms[key] for key in ROBIN)
    if not bool(loss.isfinite()):
        raise FloatingPointError("Pérdida de entrenamiento no finita")
    loss.backward()
    return {key: float(v.detach()) for key, v in terms.items()}, float(loss.detach())


# ----------------------------------------------------------------------------------------------------- validation
def validate(model, val, Wv, st, ns, tau):
    model.eval()
    model.requires_grad_(False)
    B, dev = val.B, val.x.device
    sq = {key: 0. for key in SUPERVISED + RESIDUALS + ROBIN}
    cnt = dict.fromkeys(sq, 0)
    nodes_all, faces_all = torch.arange(N, device=dev), torch.arange(N - 1, device=dev)
    for rows in torch.arange(len(val.d), device=dev).split(VAL_CHUNK):
        M = len(rows)
        out = evaluate(model, val, Wv, st, ns, rows, nodes_all.expand(M, -1), faces_all.expand(M, -1), False)
        for key, e in out.err.items():
            sq[key] += float(e.detach().sum()); cnt[key] += e.numel()
        for key, r in out.robin.items():
            sq[key] += float(r.square().sum()); cnt[key] += r.numel()
        c, a, b = out.c, out.a, out.b
        n, p = dd.n_density(c.m, a.phi, a.phin), dd.p_density(c.m, a.phi, a.phip)
        R = dd.recombination(c.m, n, p)
        G, nd = B.G[c.d].double(), B.ND[c.d].double()
        djn, djp = grad(a.jn, out.s_n, c, False), grad(a.jp, out.s_n, c, False)
        nf, pf = dd.n_density(c.m, b.phi, b.phin), dd.p_density(c.m, b.phi, b.phip)
        jl = Wv.jl[rows, None]
        idn = nodes_all[None]
        mask_n = (idn >= 1) & (idn <= N - 2) & ((idn < jl - 1) | (idn > jl + 2))
        idf = faces_all[None]
        mask_f = (idf < jl - 2) | (idf > jl + 2)
        res = {"poisson": (-c.m.eps * out.ddphi - (p - n + nd), mask_n),
               "continuidad_n": (djn + G - R, mask_n), "continuidad_p": (djp - G + R, mask_n),
               "transporte_n": (b.jn - c.m.mn * nf * out.dn_f, mask_f),
               "transporte_p": (b.jp - c.m.mp * pf * out.dp_f, mask_f)}
        for key, (r, m) in res.items():
            m = m.expand_as(r)
            sq[key] += float(r.detach()[m].square().sum()); cnt[key] += int(m.sum())
    rmse = {key: math.sqrt(sq[key] / cnt[key]) for key in sq}
    report = {"supervised_rmse_normalised": {key: rmse[key] for key in SUPERVISED},
              "residual_x_base": {key: rmse[key] / tau[key] for key in RESIDUALS},
              "robin_x_base": {key: rmse[key] / tau[key] for key in ROBIN},
              "residual_rmse": {key: rmse[key] for key in RESIDUALS + ROBIN}}
    report["pce"] = pce_validation(model, val, st)
    for prm in model.profile.parameters():
        prm.requires_grad_(True)
    vals = [x for block in report.values() for key, x in block.items() if not key.startswith("Vmp")]
    if not all(math.isfinite(x) for x in vals):
        raise FloatingPointError("Validación no finita")
    return report


@torch.no_grad()
def pce_validation(model, val, st):
    B, dev = val.B, val.x.device
    d_all, k_all = B.VM.nonzero(as_tuple=True)
    pred = np.full(tuple(B.VM.shape), np.nan); ref = np.full_like(pred, np.nan)
    faces = torch.arange(N - 1, device=dev)
    for d, k in zip(d_all.split(96), k_all.split(96)):
        c = ctx_of(val, st, d, k)
        b = forward(model, val, c, val.sf[d].double())
        jt = ((b.jn + b.jp).mean(1) * v3.J0).cpu().numpy()
        pred[d.cpu().numpy(), k.cpu().numpy()] = jt
        ref[d.cpu().numpy(), k.cpu().numpy()] = ((B.JN[d, k] + B.JP[d, k]).double().mean(1) * v3.J0).cpu().numpy()
    del faces
    err, rel, verr, vrel = [], [], [], []
    for i, count in enumerate(val.count):
        v = val.volts[i, :count]
        a = v3.pce.jv_summary(v, pred[i, :count], val.p_in[i])
        t = v3.pce.jv_summary(v, ref[i, :count], val.p_in[i])
        err.append(100 * abs(a["pce"] - t["pce"])); rel.append(100 * abs(a["pce"] - t["pce"]) / abs(t["pce"]))
        verr.append(1000 * abs(a["vmax"] - t["vmax"])); vrel.append(100 * abs(a["vmax"] - t["vmax"]) / abs(t["vmax"]))
    err, rel, verr, vrel = (np.asarray(x) for x in (err, rel, verr, vrel))
    if not (np.isfinite(err).all() and np.isfinite(rel).all()):
        raise FloatingPointError("PCE no finita en validación")
    delta = 1000 * (pred - ref)[np.isfinite(ref)]
    return {"PCE_MAE_pp": float(err.mean()), "PCE_RMSE_pp": float(np.sqrt((err ** 2).mean())),
            "rel_mean_pct": float(rel.mean()), "rel_p95_pct": float(np.quantile(rel, .95)),
            "rel_max_pct": float(rel.max()), "within_1pct": int((rel <= 1).sum()), "devices": int(len(rel)),
            "JV_RMSE_mA_cm2": float(np.sqrt((delta ** 2).mean())),
            "Vmp_MAE_mV": float(np.nanmean(verr)) if np.isfinite(verr).any() else float("nan"),
            "Vmp_rel_mean_pct": float(np.nanmean(vrel)) if np.isfinite(vrel).any() else float("nan"),
            "Vmp_rel_max_pct": float(np.nanmax(vrel)) if np.isfinite(vrel).any() else float("nan"),
            "Vmp_undefined": int((~np.isfinite(verr)).sum())}


def line_of(report, epoch, epochs, step, steps):
    p = report["pce"]
    rx = " ".join(f"{k}={v:.2e}x" for k, v in report["residual_x_base"].items())
    bx = " ".join(f"{k}={v:.2e}x" for k, v in report["robin_x_base"].items())
    sx = " ".join(f"{k}={v:.3g}" for k, v in report["supervised_rmse_normalised"].items())
    return (f"época {epoch}/{epochs} paso {step}/{steps} | PCE MAE {p['PCE_MAE_pp']:.4f} pp | rel media "
            f"{p['rel_mean_pct']:.2f} % p95 {p['rel_p95_pct']:.2f} % máx {p['rel_max_pct']:.2f} % | dentro 1 %: "
            f"{p['within_1pct']}/{p['devices']} | Vmp MAE {p['Vmp_MAE_mV']:.2f} mV (rel media {p['Vmp_rel_mean_pct']:.2f} %)\n    residuos/base: {rx}\n    Robin/base: {bx}\n"
            f"    salidas (RMSE normalizado): {sx}")


# --------------------------------------------------------------------------------------------------------- checks
@torch.no_grad()
def preflight(model, train, W, st, val):
    # cache equals the on-the-fly labels of evaluar_N
    t = torch.arange(0, len(train.d), max(1, len(train.d) // 50), device=train.x.device)
    L = E.labels(train, train.d[t], train.k[t])
    for name, cached in (("face_phi_n", W.dn[t]), ("face_phi_p", W.dp[t]), ("dd_phi", W.dd[t])):
        torch.testing.assert_close(cached, L[name], rtol=1e-12, atol=0, equal_nan=True)
    # hard constraints of the decoder at the contacts and phi_p <= 0
    rows = torch.arange(8, device=train.x.device)
    c = ctx_of(train, st, train.d[rows], train.k[rows])
    a = forward(model, train, c, train.B.S[c.d].double())
    b = forward(model, train, c, train.sf[c.d].double())
    torch.testing.assert_close(a.phi[:, 0], c.phi0[:, 0], rtol=0, atol=1e-12)
    torch.testing.assert_close(a.phi[:, -1], (c.phiL + c.v)[:, 0], rtol=0, atol=1e-12)
    if not (float(b.jn[:, -1].abs().max()) < 1e-30 and float(b.jp[:, 0].abs().max()) < 1e-30):
        raise RuntimeError("Jn(L) o Jp(0) no son cero por construcción")
    if float(a.phip.max()) > 0:
        raise RuntimeError("phi_p > 0")
    print("PREFLIGHT: caché = etiquetas al vuelo; contactos duros exactos; phi_p <= 0", flush=True)


# ----------------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    tau = read_tau()
    root = v10.fixed_root()
    refs_tr, rows = pilot.split_refs(root, "train")
    specs = data_m.xi_specs(rows)
    refs_va, _ = pilot.split_refs(root, "val")
    if (len(refs_tr), len(refs_va)) != (1566, 195):
        raise ValueError("Se requiere la partición fija completa")
    train = pilot.load_data(refs_tr, specs, args.device)
    val = pilot.load_data(refs_va, specs, args.device)
    st = v10.Stats8(train, torch.arange(train.B.D, device=train.x.device))
    W = load_window(train, refs_tr, "train", root)
    Wv = load_window(val, refs_va, "val", root)
    ns = norm_stats(train, W)
    zstd = target_std(train, st)
    print("tau: " + json.dumps(tau), flush=True)
    print("escalas (std train): " + json.dumps(ns), flush=True)
    print("std train de z_phi, z_n, z_p: " + json.dumps(zstd), flush=True)
    torch.manual_seed(args.seed)
    model = Net23(train.x.shape[1]).to(args.device)
    params = list(model.profile.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    preflight(model, train, W, st, val)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    if args.preflight_only:
        rows_ = torch.randperm(len(train.d), device=args.device, generator=gen)[:BATCH]
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        terms, loss = train_step(model, train, W, st, ns, tau, rows_, gen)
        torch.cuda.synchronize(); t_step = time.time() - t0
        if not all(p.grad is not None and bool(p.grad.isfinite().all()) for p in params):
            raise FloatingPointError("Gradiente ausente o no finito")
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError("Gradiente fuera del perfil")
        peak = torch.cuda.max_memory_allocated() / 2**30
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); t0 = time.time()
            train_step(model, train, W, st, ns, tau, rows_, gen)
            torch.cuda.synchronize(); t_step = time.time() - t0
        t0 = time.time(); report = validate(model, val, Wv, st, ns, tau); t_val = time.time() - t0
        spe = math.ceil(len(train.d) / BATCH)
        print("PREFLIGHT PASS " + json.dumps({"terms_step0": terms, "loss": loss, "peak_GiB": peak,
                                              "step_s": t_step, "val_s": t_val, "steps_per_epoch": spe,
                                              "epoch_min_est": (spe * t_step + t_val) / 60}), flush=True)
        print(line_of(report, 0, args.epochs, 0, 0), flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    spe = math.ceil(len(train.d) / BATCH)
    steps = args.epochs * spe
    warm = max(1, min(500, steps // 10))
    config = dict(spec="odd/tasks/vmp23-muestreo-derivadas.md S2-S13", seed=args.seed, epochs=args.epochs,
                  batch_states=BATCH, steps_per_epoch=spe, steps=steps, lr=LR, warm_steps=warm,
                  scheduler="VMP22 warmup + cosine to 2 %", clip=1, samples=SAMPLES, contact_each=CONTACT_EACH,
                  centre=CENTRE, data_weight=DATA_WEIGHT, robin_loss="log1p((r/tau)^2)", tau=tau, norm=ns,
                  target_std=zstd, physics_in_loss=False, vmp_supervised=False, initialization="scratch",
                  network="Net13 inputs, 384x4, five raw outputs", split_sha=v18.SPLIT_SHA,
                  cache_sha256={"train": W.sha, "val": Wv.sha},
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  best_selection="val PCE MAE (pp) from the predicted full J-V curve")
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    opt = torch.optim.Adam(params, lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1., (i + 1) / warm) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(i, steps) / steps))))
    history = []

    def record(epoch, step, report, train_terms):
        history.append({"epoch": epoch, "step": step, "train_terms": train_terms, **report})
        (args.out / "history.json").write_text(json.dumps(history, indent=1) + "\n")
        print(line_of(report, epoch, args.epochs, step, steps), flush=True)

    report = validate(model, val, Wv, st, ns, tau)
    record(0, 0, report, {})
    best = math.inf
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train.d), device=args.device, generator=gen)
        acc, nb, t0 = {}, 0, time.time()
        for rows_ in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            terms, loss = train_step(model, train, W, st, ns, tau, rows_, gen)
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True))
            opt.step(); sched.step(); step += 1; nb += 1
            for key, v in terms.items():
                acc[key] = acc.get(key, 0.) + v
            acc["loss"] = acc.get("loss", 0.) + loss
            acc["grad_norm"] = acc.get("grad_norm", 0.) + norm
        train_terms = {key: v / nb for key, v in acc.items()}
        train_terms["epoch_s"] = time.time() - t0
        print(f"[train] época {epoch}: " + " ".join(f"{k}={v:.4g}" for k, v in train_terms.items()), flush=True)
        report = validate(model, val, Wv, st, ns, tau)
        record(epoch, step, report, train_terms)
        ckpt = {"model": model.state_dict(), "epoch": epoch, "step": step, "stats": vars(st), "norm": ns,
                "tau": tau, "validation": report}
        torch.save(ckpt, args.out / "last.pt")
        if report["pce"]["PCE_MAE_pp"] < best:
            best = report["pce"]["PCE_MAE_pp"]
            torch.save(ckpt, args.out / "best.pt")
    (args.out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    print(f"VMP23 DONE | mejor PCE MAE {best:.4f} pp", flush=True)


if __name__ == "__main__":
    main()
