"""VMP4: VMP r3 with hard edges on every output, asinh transforms for the quasi-Fermi potentials and fixed selection.

Decision: VMP4/DECISION_r1.md. Everything not listed here is VMP r3 (VMP/vmp3.py, reused, not copied):
  phi   = line + 4 s(1-s) A_phi q_phi,  line = phi0 + (phiL + v - phi0) s      -> phi(0), phi(L) exact
  phi_n = cn (1-s) + a sinh(sig_n z_n),  z_n = Zn tanh(s q_n / Zn)               -> phi_n(0) = cn exact
  phi_p = -v - cp s + a sinh(sig_p z_p),  z_p = Zp tanh((1-s) q_p / Zp)          -> phi_p(L) = -v - cp exact
  cn, cp: deltapv Robin rows solved for the edge value from the predicted contact currents (robin_offsets);
  Zn, Zp = 1.1 x max |z| on train: decoded phi_n, phi_p stay inside the data range (500-step check: unbounded sinh
  produced phi_n up to 146 kT vs 47 stored).
  currents: UJ ansatz with zeros on dPV's contact FACES (Jn(last face) = 0 = Snr, Jp(first face) = 0 = Spl).
  currents: UJ ansatz (jn(1) = jp(0) = 0, jn + jp = T), unchanged.
Losses are taken in the scaled spaces (phi - phi_true)/A_phi, z_n, z_p (never divided by s or s(1-s)).
Network inputs (xi, one-hots, s, v/v_max) are centred to [-1, 1] inside the model. v = V/V_th enters only the ansatz
and the physics (one division by V_th, in cpts.pack). A_phi, sig_n, sig_p from TRAIN windows only; a = 1 kT.
Selection: multi-metric val score sum_m MAE_m / std_m(train) over PCE, Voc, Jsc, FF, only for step >= phys_start, in both
arms (L03). phys_dev = 16. Self-test (can fail): encode -> decode round trip, exact edges, physics floor of stored data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VMP"))
sys.path.insert(0, str(HERE.parent / "CPTS"))
import vmp3 as v3  # noqa: E402
from vmp import mlp  # noqa: E402
from Staged_PINN_Solar import weights  # noqa: E402

A_QF = 1.0                     # kT, asinh scale of phi_n and phi_p + v (DECISION_r1 item 2)
N, W, K = v3.N, v3.W, v3.W + 1
F0, FL = 0.5 / (N - 1), 1 - 0.5 / (N - 1)   # first / last face of dPV's uniform grid (checked in self_test)


class VMP4Net(nn.Module):
    """Same backbone as vmp.VMPNet (profile, T head, Voc head); inputs centred to [-1, 1]."""

    def __init__(self, n_dev, width, depth):
        super().__init__()
        self.profile = mlp(n_dev + 2, width, depth, 4)      # q_phi, q_n, q_p, u
        self.t_head = mlp(n_dev + 1, width, depth, 1)
        self.voc_net = mlp(n_dev, width, max(2, depth // 2), 1)

    def voc(self, x):
        return self.voc_net(2 * x - 1)

    def terminal(self, x, v, t_mean, t_std):
        return self.t_head(torch.cat((2 * x - 1, 2 * v[:, None] - 1), 1)).squeeze(-1) * t_std + t_mean

    def forward(self, s, x, v, t_mean, t_std):
        out = self.profile(torch.cat((2 * s[:, None] - 1, 2 * x - 1, 2 * v[:, None] - 1), 1))
        T = self.terminal(x, v, t_mean, t_std)
        # UJ ansatz with its zeros on dPV's contact faces: Jn(last face) = 0 (Snr = 0), Jp(first face) = 0 (Spl = 0)
        jn = (FL - s) / (FL - F0) * T + (s - F0) * (FL - s) * out[:, 3]
        return out[:, :3], jn, T - jn, T


class Stats4(v3.Stats):
    """r3 scales (currents, T, Voc, v_max) plus the potential scales of the new output layer (train windows)."""

    def __init__(self, tr, ids):
        super().__init__(tr, ids)
        B = tr.B
        d, k = ids[:, None], tr.idx[ids]
        s = B.S[ids][:, None, :]
        vd = B.V[d, k][..., None]
        line = B.PHI0[ids][:, None, None] + (B.PHIL[ids][:, None, None] + vd - B.PHI0[ids][:, None, None]) * s
        self.A_phi = float((B.POT[d, k, :, 0] - line).std())
        self.sig_n = float(torch.asinh(B.POT[d, k, :, 1] / A_QF).std())
        self.sig_p = float(torch.asinh((B.POT[d, k, :, 2] + vd) / A_QF).std())
        self.a = A_QF
        # output bounds in loss space: 1.1 x the largest |z| on train, so decoded potentials stay in the data range
        self.Zn = 1.1 * float((torch.asinh(B.POT[d, k, :, 1] / A_QF) / self.sig_n).abs().max())
        self.Zp = 1.1 * float((torch.asinh((B.POT[d, k, :, 2] + vd) / A_QF) / self.sig_p).abs().max())


def encode(pot, s, phi0, phiL, vd, st):
    """Stored potentials -> training targets in the loss spaces (float64)."""
    line = phi0 + (phiL + vd - phi0) * s
    return ((pot[0] - line) / st.A_phi, torch.asinh(pot[1] / st.a) / st.sig_n,
            torch.asinh((pot[2] + vd) / st.a) / st.sig_p)


def decode(q, s, phi0, phiL, vd, st, cn=0.0, cp=0.0):
    """Network outputs q = (q_phi, q_n, q_p) -> (phi, phi_n, phi_p) with every potential edge exact, float64.
    cn = phi_n(0), cp = -(phi_p(L) + v): Robin offsets solved from the contact currents (robin_offsets)."""
    q = q.double()
    line = phi0 + (phiL + vd - phi0) * s
    phi = line + 4 * s * (1 - s) * st.A_phi * q[..., 0]
    phi_n = cn * (1 - s) + st.a * torch.sinh(st.sig_n * st.Zn * torch.tanh(s * q[..., 1] / st.Zn))
    phi_p = -vd - cp * s + st.a * torch.sinh(st.sig_p * st.Zp * torch.tanh((1 - s) * q[..., 2] / st.Zp))
    return phi, phi_n, phi_p


def robin_offsets(data, d, Jn0, JpL):
    """deltapv Robin rows solved for the quasi-Fermi edge values (exact, with phi(0) = phi0, phi(L) = phiL + v):
    Jn(0) = Snl (n0 - neq0)  <=>  phi_n(0) = log1p(Jn0 / (Snl neq0));
    Jp(L) = Spr (pL - peqL)  <=>  phi_p(L) = -v - log1p(JpL / (Spr peqL))."""
    B = data.B
    m = v3.matns(B, d)
    neq0 = m.Nc * torch.exp(m.Chi + B.PHI0[d])
    peqL = m.Nv * torch.exp(-m.Chi - m.Eg - B.PHIL[d])
    cn = torch.log1p((Jn0 / (B.Snl * neq0)).clamp_min(-0.999))
    cp = torch.log1p((JpL / (B.Spr * peqL)).clamp_min(-0.999))
    return cn, cp


def data_terms(model, data, st, ids, points, gen):
    """r3 data loss with the potential terms taken in the new loss spaces."""
    Bn, B = len(ids), data.B
    dev = B.S.device
    ni = torch.randint(0, N, (Bn, K, points), generator=gen, device=dev)
    fi = torch.randint(0, N - 1, (Bn, K, points), generator=gen, device=dev)
    d3, k3 = ids[:, None, None], data.idx[ids][:, :, None]
    sn = B.S[d3, ni]
    s = torch.cat((sn, data.sf[d3, fi]), -1).float()
    x = data.x[ids][:, None, None, :].expand(Bn, K, 2 * points, data.x.shape[1])
    vin = v3.v_in(data, ids[:, None], data.idx[ids], st)[:, :, None].expand(Bn, K, 2 * points)
    q, jn, jp, _ = model(s.reshape(-1), x.reshape(-1, x.shape[-1]), vin.reshape(-1), st.t_mean, st.t_std)
    q = q.reshape(Bn, K, 2 * points, 3)[..., :points, :]
    jn, jp = jn.reshape(Bn, K, 2 * points), jp.reshape(Bn, K, 2 * points)
    vd = B.V[d3, k3]
    tgt = encode([B.POT[d3, k3, ni, c] for c in range(3)], sn, B.PHI0[d3], B.PHIL[d3], vd, st)
    snf = sn.float()
    pred = (4 * snf * (1 - snf) * q[..., 0], st.Zn * torch.tanh(snf * q[..., 1] / st.Zn),
            st.Zp * torch.tanh((1 - snf) * q[..., 2] / st.Zp))
    out = {name: torch.mean((p_ - t_.float()) ** 2) for name, p_, t_ in zip(("phi", "phi_n", "phi_p"), pred, tgt)}
    jg = data.jgen[ids][:, None, None]
    for name, pr, ref in (("jn", jn, B.JN), ("jp", jp, B.JP)):
        z = ((ref[d3, k3, fi] / jg - st.mean[name]) / st.std[name]).float()
        out[name] = torch.mean(((pr[..., points:] - st.mean[name]) / st.std[name] - z) ** 2)
    k2 = data.idx[ids]
    t_ref = (B.JN[ids[:, None], k2] + B.JP[ids[:, None], k2]).mean(-1) / data.jgen[ids][:, None]
    t_z = (model.terminal(data.x[ids][:, None, :].expand(Bn, K, data.x.shape[1]).reshape(-1, data.x.shape[1]),
                          v3.v_in(data, ids[:, None], k2, st).reshape(-1), 0.0, 1.0)).reshape(Bn, K)
    out["T"] = torch.mean((t_z - ((t_ref - st.t_mean) / st.t_std).float()) ** 2)
    voc_z = torch.as_tensor((data.target[ids.cpu().numpy(), 1] - st.voc_mean) / st.voc_std,
                            dtype=torch.float32, device=dev)
    out["voc"] = torch.mean((model.voc(data.x[ids]).squeeze(-1) - voc_z) ** 2)
    return out


def predict_state(model, data, d, k, st):
    """Decoded state on the full grid: potentials [M, N] (hard edges), face currents [M, N-1] (dimensionless)."""
    M, B = d.numel(), data.B
    x = data.x[d]
    vin = v3.v_in(data, d, k, st)
    sn, sf = B.S[d], data.sf[d]
    xn = x[:, None, :].expand(M, N, x.shape[1]).reshape(-1, x.shape[1])
    xf = x[:, None, :].expand(M, N - 1, x.shape[1]).reshape(-1, x.shape[1])
    q, _, _, _ = model(sn.float().reshape(-1), xn, vin[:, None].expand(M, N).reshape(-1), st.t_mean, st.t_std)
    _, jn, jp, _ = model(sf.float().reshape(-1), xf, vin[:, None].expand(M, N - 1).reshape(-1), st.t_mean, st.t_std)
    jg = data.jgen[d][:, None]
    Jn, Jp = jn.double().reshape(M, N - 1) * jg, jp.double().reshape(M, N - 1) * jg
    cn, cp = robin_offsets(data, d, Jn[:, 0], Jp[:, -1])
    pot = decode(q.reshape(M, N, 3), sn, B.PHI0[d][:, None], B.PHIL[d][:, None], B.V[d, k][:, None], st,
                 cn[:, None], cp[:, None])
    return list(pot), Jn, Jp


def physics_terms(model, data, ids, st, n_dev):
    d = ids[:n_dev, None].expand(-1, K).reshape(-1)
    k = data.idx[ids[:n_dev]].reshape(-1)
    pot, Jn, Jp = predict_state(model, data, d, k, st)
    r = v3.phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=Jn, Jp=Jp, **v3.state_args(data, d, k))
    return {t: torch.log1p(r[t] ** 2).mean() for t in v3.PHYS_TERMS}


@torch.no_grad()
def state_report(model, data, st, chunk=8, pred=None):
    """Physics residuals (|r| median/p95), potential errors vs stored, edge errors and phi_p sign on all states."""
    acc = {t: [] for t in v3.PHYS_TERMS}
    err = {c: [] for c in ("phi", "phi_n", "phi_p", "jn", "jp")}
    edge, pos = [], []
    for a0 in range(0, data.B.D, chunk):
        ids = torch.arange(a0, min(a0 + chunk, data.B.D), device=data.B.S.device)
        d = ids[:, None].expand(-1, K).reshape(-1)
        k = data.idx[ids].reshape(-1)
        pot, Jn, Jp = (pred or predict_state)(model, data, d, k, st)
        r = v3.phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=Jn, Jp=Jp, **v3.state_args(data, d, k))
        for t in v3.PHYS_TERMS:
            acc[t].append(r[t].abs().reshape(-1).cpu())
        for c, n in enumerate(("phi", "phi_n", "phi_p")):
            err[n].append((pot[c] - data.B.POT[d, k, :, c]).abs().reshape(-1).cpu())
        jg = data.jgen[d][:, None]
        err["jn"].append(((Jn - data.B.JN[d, k]) / jg).abs().reshape(-1).cpu())
        err["jp"].append(((Jp - data.B.JP[d, k]) / jg).abs().reshape(-1).cpu())
        B = data.B
        edge.append(torch.stack([(pot[0][:, 0] - B.PHI0[d]).abs(), (pot[0][:, -1] - B.PHIL[d] - B.V[d, k]).abs(),
                                 pot[1][:, 0].abs(), (pot[2][:, -1] + B.V[d, k]).abs()], -1).cpu())
        pos.append((pot[2] > 1e-6).float().reshape(-1).cpu())
    rep = {}
    for t in v3.PHYS_TERMS:
        a = torch.cat(acc[t]).numpy()
        rep[t] = {"median": float(np.median(a)), "p95": float(np.percentile(a, 95))}
    for n in err:
        a = torch.cat(err[n]).numpy()
        rep[f"err_{n}"] = {"median": float(np.median(a)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}
    rep["edge_max_abs"] = torch.cat(edge).amax(0).tolist()
    rep["bc_rows_max_abs"] = float(torch.cat(acc["bc"]).max())
    rep["frac_phi_p_positive"] = float(torch.cat(pos).mean())
    return rep


def score(rep, tr, ids_np):
    sd = tr.target[ids_np].std(0)
    maes = [rep[m]["mae"] for m in v3.METRICS]
    if None in maes:
        return math.inf
    return float(sum(m / (s_ * v3.UNIT[n]) for m, s_, n in zip(maes, sd, v3.METRICS)))


def fit(args, tr, va, ids_np, st, out: Path, log):
    torch.manual_seed(args.seed)
    model = VMP4Net(tr.x.shape[1], args.width, args.depth).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    ids_all = torch.as_tensor(ids_np, device=args.device)
    lam = {k_: 1.0 for k_ in v3.DATA_TERMS + v3.PHYS_TERMS}
    best, hist, t0 = math.inf, [], time.time()
    order = torch.empty(0, dtype=torch.long, device=args.device)
    for step in range(args.steps):
        if order.numel() < args.batch:
            order = torch.cat([order, ids_all[torch.randperm(len(ids_all), generator=gen, device=args.device)]])
        ids, order = order[:args.batch], order[args.batch:]
        terms = data_terms(model, tr, st, ids, args.points, gen)
        names = list(v3.DATA_TERMS)
        if step == 0:
            g = weights.term_gradients(terms, model.parameters())
            nr = {k_: float(np.linalg.norm(g[k_].astype(np.float64))) for k_ in names}
            ref = float(np.mean(list(nr.values())))
            lam.update({k_: ref / nr[k_] if nr[k_] > 0 else 1.0 for k_ in names})
        if args.arm == "phys" and step >= args.phys_start:
            terms.update(physics_terms(model, tr, ids, st, args.phys_dev))
            names += list(v3.PHYS_TERMS)
            if (step - args.phys_start) % 200 == 0:
                g = weights.term_gradients(terms, model.parameters())
                nr = {k_: float(np.linalg.norm(g[k_].astype(np.float64))) for k_ in names}
                ref = float(np.mean([lam[k_] * nr[k_] for k_ in v3.DATA_TERMS]))
                lam.update({k_: ref / nr[k_] if nr[k_] > 0 else 0.0 for k_ in v3.PHYS_TERMS})
        loss = sum(lam[k_] * terms[k_] for k_ in names)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}: " + str({k_: float(terms[k_]) for k_ in names}))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        done = step + 1
        if done % args.eval_every == 0 or done == args.steps:
            model.eval()
            rep = v3.evaluate(model, va, st)
            model.train()
            sc = score(rep, tr, ids_np)
            eligible = done >= args.phys_start            # same window in both arms (L03, DECISION_r1 item 4)
            hist.append({"step": done, "score": sc, "eligible": eligible, **{k_: float(terms[k_]) for k_ in names},
                         **{f"lam_{k_}": lam[k_] for k_ in names},
                         **{f"val_{m}_mae": rep[m]["mae"] for m in v3.METRICS}, "no_crossing": rep["no_crossing"]})
            if eligible and sc < best:
                best = sc
                torch.save({"model": model.state_dict(), "step": done, "stats": st.as_dict()}, out / "best.pt")
            log(f"[{args.arm}/{args.frac:g}] step {done}/{args.steps} " +
                " ".join(f"{k_}={float(terms[k_]):.3g}" for k_ in names) +
                f" | val score={sc:.4f} " + " ".join(f"{m}={rep[m]['mae']:.4g}" for m in v3.METRICS) +
                f" nc={rep['no_crossing']}{' *' if eligible and sc == best else ''} ({time.time() - t0:.0f}s)")
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    return model


def self_test(tr, st, log):
    """Round trip encode -> decode on stored train windows, exact edges for any q, stored-state physics floor."""
    B = tr.B
    ids = torch.arange(min(64, B.D), device=B.S.device)
    d, k = ids[:, None], tr.idx[ids]
    s = B.S[ids][:, None, :].expand(-1, K, -1)
    vd = B.V[d, k][..., None]
    phi0, phiL = B.PHI0[ids][:, None, None], B.PHIL[ids][:, None, None]
    pot = [B.POT[d, k, :, c] for c in range(3)]
    t = encode(pot, s, phi0, phiL, vd, st)
    inner = (s > 0) & (s < 1)
    q = torch.stack([torch.where(inner, t[0] / (4 * s * (1 - s)).clamp_min(1e-300), 0 * s),
                     torch.where(s > 0, st.Zn * torch.atanh(t[1] / st.Zn) / s.clamp_min(1e-300), 0 * s),
                     torch.where(s < 1, st.Zp * torch.atanh(t[2] / st.Zp) / (1 - s).clamp_min(1e-300), 0 * s)], -1)
    rt = decode(q, s, phi0, phiL, vd, st)
    err = [float((a - b).abs().max()) for a, b in zip(rt, pot)]
    rnd = decode(torch.randn_like(q) * 3, s, phi0, phiL, vd, st)
    edges = [float((rnd[0][..., 0] - phi0[..., 0]).abs().max()), float((rnd[0][..., -1] - phiL[..., 0] - vd[..., 0]).abs().max()),
             float(rnd[1][..., 0].abs().max()), float((rnd[2][..., -1] + vd[..., 0]).abs().max())]
    log(f"[self_test] scales A_phi={st.A_phi:.4g} sig_n={st.sig_n:.4g} sig_p={st.sig_p:.4g} a={st.a} Zn={st.Zn:.4g} Zp={st.Zp:.4g}; "
        f"round-trip max err (kT) {err} (edge nodes carry the dPV edge error <= 5.4e-5); random-q edge err {edges}")
    tz = [float(x[inner].std()) for x in t]
    log(f"[self_test] target std in loss space: phi {tz[0]:.3f} z_n {tz[1]:.3f} z_p {tz[2]:.3f}")
    assert max(err) < 1e-4 and max(edges) < 1e-9, (err, edges)
    assert torch.allclose(tr.sf[:, 0], torch.full_like(tr.sf[:, 0], F0)) and \
        torch.allclose(tr.sf[:, -1], torch.full_like(tr.sf[:, -1], FL)), "contact faces not at F0/FL"
    torch.manual_seed(1)
    net = VMP4Net(tr.x.shape[1], 32, 2).to(B.S.device)
    dd_ = ids[:8, None].expand(-1, K).reshape(-1)
    kk_ = tr.idx[ids[:8]].reshape(-1)
    with torch.no_grad():
        pot_r, Jn_r, Jp_r = predict_state(net, tr, dd_, kk_, st)
        bc = v3.phys_residuals(phi=pot_r[0], phin=pot_r[1], phip=pot_r[2], Jn=Jn_r, Jp=Jp_r,
                               **v3.state_args(tr, dd_, kk_))["bc"]
    log(f"[self_test] random network, all 6 contact rows max |r| = {float(bc.abs().max()):.2e} "
        f"(order: Robin n(0), Jn(L), Jp(0), Robin p(L), phi(0), phi(L))")
    assert float(bc.abs().max()) < 1e-6, bc.abs().amax(0)
    floor = v3.physics_report(tr, st, None)
    lim = {"cont": 1e-3, "pois": 1e-6, "sg": 1e-6, "bc": 1e-3}
    assert all(floor[t_]["p95"] <= lim[t_] for t_ in v3.PHYS_TERMS), floor
    log("[self_test] PASS " + json.dumps(floor))
    return floor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path(os.environ.get("DPV_BASE_FIXED",
                                                                    str(Path.home() / "smindiola/data/base_fixed"))))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=("data", "phys"), required=True)
    p.add_argument("--frac", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--lr", type=float, default=7.35e-4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--points", type=int, default=96)
    p.add_argument("--steps", type=int, default=44000)
    p.add_argument("--phys-dev", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--self-test-only", action="store_true")
    args = p.parse_args()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.smoke and args.steps == 44000:
        args.steps = 300
    if args.smoke:
        args.eval_every = max(1, args.steps // 4)
    args.phys_start = args.steps // 3
    args.out.mkdir(parents=True, exist_ok=True)
    logf = open(args.out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    devs_tr, specs = v3.load_split(args.data, "train")
    tr = v3.Data(devs_tr, args.device)
    ids = v3.subset(tr, args.frac, devs_tr)
    st = Stats4(tr, torch.as_tensor(ids, device=args.device))
    log(f"arm={args.arm} frac={args.frac} seed={args.seed} train devices {len(ids)}/{tr.B.D} steps={args.steps} "
        f"phys_start={args.phys_start} phys_dev={args.phys_dev}")
    floor = self_test(tr, st, log)
    if args.self_test_only:
        return
    va = v3.Data(v3.load_split(args.data, "val", specs)[0], args.device)
    model = fit(args, tr, va, ids, st, args.out, log)
    ck = torch.load(args.out / "best.pt", map_location=args.device)
    model.load_state_dict(ck["model"])
    model.eval()
    res = {"config": {k_: (str(x) if isinstance(x, Path) else x) for k_, x in vars(args).items()},
           "best_step": ck["step"], "train_floor": floor, "val": v3.evaluate(model, va, st),
           "val_state": state_report(model, va, st)}
    if not args.smoke:
        te = v3.Data(v3.load_split(args.data, "test", specs)[0], args.device)
        res["test"] = v3.evaluate(model, te, st)
        res["test_state"] = state_report(model, te, st)
    (args.out / "results.json").write_text(json.dumps(res, indent=1))
    log("FINAL " + json.dumps({k_: res[k_] for k_ in res if k_ in ("best_step", "val", "test")}))
    log("VMP4 DONE")


if __name__ == "__main__":
    main()
