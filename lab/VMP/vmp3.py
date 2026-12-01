"""VMP r3: 5-output device-state network (phi, phi_n, phi_p, Jn, Jp) with deltapv physics, 2x2 design.

Design (operator, 2026-11-18): arms {data, phys} x {100 %, 25 % of train}, on THE fixed split (base_fixed, guide rule 10;
whole converged curves, rule 9). Network = VMP r2 (vmp.VMPNet, hard UJ currents: jn = (1-s)T + s(1-s)u, jp = T - jn,
so Jn(L) = Jp(0) = 0, the E1 selective contacts Snr = Spl = 0). Currents are network OUTPUTS (guide rule 12).
Data per device = V=0 plus the last W=8 stored voltages (r2 window), all 500 nodes / 499 faces.

Physics (phys arm only, from step steps/3 on; deltapv's discrete equations in their own form, dpv_discrete, rule 1):
  cont  ddn = -R + G + diff(Jn)/ave_dx, ddp = R - G + diff(Jp)/ave_dx, R (SRH + rad + Auger) from predicted potentials,
        Jn, Jp the PREDICTED face currents; scaled by max|G| (as scaled_residual_F)
  pois  deltapv Poisson rows on predicted phi, n, p; scaled by max(n, p, |Ndop|)
  sg    Scharfetter-Gummel solved for the potential step (well conditioned, kT units):
        expm1(phi_n,i+1 - phi_n,i) - Jn dx / (mn Q_n e^{phi_n,i}),  expm1(-(phi_p,i+1 - phi_p,i)) - Jp dx / (mp Q_p e^{-phi_p,i})
        (the same equation as Jn = mn Q_n (e^{phi_n,i+1} - e^{phi_n,i}) / dx, divided by mn Q_n e^{phi_n,i} / dx)
  bc    Robin rows: (n0 - neq0 - Jn(0)/Snl)/neq0 and (pL - peqL - Jp(L)/Spr)/peqL (density form, same equations),
        Jn(L) + Snr (nL - neqL), Jp(0) + Spl (p0 - peq0) over Jgen (zero by the ansatz), phi(0) - phi0, phi(L) - phiL - v
  Penalty log(1 + r^2) per row (CPTS); lambdas by gradient norm: data terms balanced once at step 0, each physics term
  rebalanced every 200 steps to the mean data-term gradient norm (L02, L27).
Self-test (L25, can fail): the stored dPV state as the "prediction" gives every physics residual at the data floor.
Selection on val PCE MAE; test read once at the end (never in --smoke).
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "CPTS"))
from vmp import VMPNet, window_index, W, STEP_V, EXTRA  # noqa: E402  (r2 network and window)
from cpts import load_split, pack, matns, MATERIALS, N, F64  # noqa: E402  (fixed-split loader)
from Staged_PINN_Solar import dpv_discrete as dd, pce, weights  # noqa: E402
from Staged_PINN_Solar.scaling import Scales  # noqa: E402

SC = Scales()
J0, VTH = SC.J0, SC.V_th
METRICS = ("pce", "voc", "jsc", "ff")
UNIT = {"pce": 100.0, "voc": 1e3, "jsc": 1.0, "ff": 1.0}      # pp, mV, A/m^2, -
DATA_TERMS = ("phi", "phi_n", "phi_p", "jn", "jp", "T", "voc")
PHYS_TERMS = ("cont", "pois", "sg", "bc")
CH = ("phi", "phi_n", "phi_p", "jn", "jp")


# ------------------------------------------------------------------ data
class Data:
    """One split packed on the GPU (cpts.pack) plus window indices, labels and per-device current scale Jgen."""

    def __init__(self, devs, device):
        self.B = B = pack(devs, device)
        self.p_in = np.array([dev.p_in_std for _, dev, _ in devs])
        self.count = B.VM.sum(1).cpu().numpy()
        self.idx = torch.as_tensor(np.stack([window_index(int(k)) for k in self.count]), device=device)   # [D, K]
        self.volts = (B.V * VTH).cpu().numpy()
        self.jgen = B.G.mean(-1) * (B.XD[:, -1] - B.XD[:, 0])                     # Gbar / delta, dimensionless
        self.sf = (B.S[:, :-1] + B.S[:, 1:]) / 2                                   # face positions
        jt = (J0 * (B.JN + B.JP).mean(-1)).cpu().numpy()                           # Eq. 13, A/cm^2
        self.target = np.array([[pce.jv_summary(self.volts[d, :k], jt[d, :k], self.p_in[d])[m] for m in METRICS]
                                for d, k in enumerate(self.count)])
        self.x = B.XI.float()


class Stats:
    """Channel scales on the TRAIN windows of the used subset only."""

    def __init__(self, tr: Data, ids):
        B, d = tr.B, ids[:, None]
        k = tr.idx[ids]
        jg = tr.jgen[ids][:, None, None]
        raw = {"phi": B.POT[d, k, :, 0], "phi_n": B.POT[d, k, :, 1], "phi_p": B.POT[d, k, :, 2],
               "jn": B.JN[d, k] / jg, "jp": B.JP[d, k] / jg}
        self.mean = {c: float(v.mean()) for c, v in raw.items()}
        self.std = {c: float(v.std()) for c, v in raw.items()}
        t = (B.JN[d, k] + B.JP[d, k]).mean(-1) / tr.jgen[ids][:, None]
        self.t_mean, self.t_std = float(t.mean()), float(t.std())
        voc = tr.target[ids.cpu().numpy(), 1]
        self.voc_mean, self.voc_std = float(voc.mean()), float(voc.std())
        self.v_max = float(max(tr.volts[i, :tr.count[i]].max() for i in ids.cpu().numpy()))

    def as_dict(self):
        return dict(self.__dict__)


def v_in(data: Data, d, k, st: Stats):
    return (data.B.V[d, k] * VTH / st.v_max).float()


# ------------------------------------------------------------------ physics (deltapv form)
def phys_residuals(m, phi, phin, phip, Jn, Jp, XD, G, ND, phi0, phiL, v, Snl, Snr, Spl, Spr, gmax, jgen):
    """deltapv rows for M states: potentials [M, N], face currents [M, N-1]; per-state scalars [M] (m: [M, 1])."""
    dx = XD[:, 1:] - XD[:, :-1]
    ave = (dx[:, :-1] + dx[:, 1:]) / 2
    n, p = dd.n_density(m, phi, phin), dd.p_density(m, phi, phip)
    R = dd.recombination(m, n, p)
    ddn = (-R[:, 1:-1] + G[:, 1:-1] + (Jn[:, 1:] - Jn[:, :-1]) / ave) / gmax[:, None]
    ddp = (R[:, 1:-1] - G[:, 1:-1] + (Jp[:, 1:] - Jp[:, :-1]) / ave) / gmax[:, None]
    dphi = phi[:, 1:] - phi[:, :-1]
    qs = torch.maximum(torch.maximum(n, p), ND.abs())[:, 1:-1].detach()
    pois = ((m.eps * dphi[:, :-1] / dx[:, :-1] - m.eps * dphi[:, 1:] / dx[:, 1:]) / ave
            - (p - n + ND)[:, 1:-1]) / qs
    psi_n = m.Chi + torch.log(m.Nc) + phi
    psi_p = m.Chi + m.Eg - torch.log(m.Nv) + phi
    Qn = dd._bernoulli_q(psi_n[:, :-1], psi_n[:, 1:], +1)
    Qp = dd._bernoulli_q(psi_p[:, :-1], psi_p[:, 1:], -1)
    sgn = torch.expm1(phin[:, 1:] - phin[:, :-1]) - Jn * dx / (m.mn * Qn * torch.exp(phin[:, :-1]))
    sgp = torch.expm1(-(phip[:, 1:] - phip[:, :-1])) - Jp * dx / (m.mp * Qp * torch.exp(-phip[:, :-1]))
    mc = lambda a: a[:, 0]                                                          # noqa: E731
    neq0 = mc(m.Nc) * torch.exp(mc(m.Chi) + phi0)
    peq0 = mc(m.Nv) * torch.exp(-mc(m.Chi) - mc(m.Eg) - phi0)
    neqL = mc(m.Nc) * torch.exp(mc(m.Chi) + phiL)
    peqL = mc(m.Nv) * torch.exp(-mc(m.Chi) - mc(m.Eg) - phiL)
    # Robin rows with S > 0 solved for the density (row / (S n_eq)): relative density error, well conditioned like sg.
    # Rows with S = 0 (Snr, Spl in base B) are current rows, held exactly by the hard ansatz Jn(L) = Jp(0) = 0.
    assert Snl > 0 and Spr > 0, "density-form Robin rows need Snl, Spr > 0 (E1 contacts)"
    bc = torch.stack([(n[:, 0] - neq0 - Jn[:, 0] / Snl) / neq0, (Jn[:, -1] + Snr * (n[:, -1] - neqL)) / jgen,
                      (Jp[:, 0] + Spl * (p[:, 0] - peq0)) / jgen, (p[:, -1] - peqL - Jp[:, -1] / Spr) / peqL,
                      phi[:, 0] - phi0, phi[:, -1] - phiL - v], -1)
    return {"cont": torch.cat([ddn, ddp], -1), "pois": pois, "sg": torch.cat([sgn, sgp], -1), "bc": bc}


def state_args(data: Data, d, k):
    B = data.B
    m = matns(B, d)
    m = type(m)(**{a: getattr(m, a)[:, None] for a in vars(m)})
    return dict(m=m, XD=B.XD[d], G=B.G[d], ND=B.ND[d], phi0=B.PHI0[d], phiL=B.PHIL[d], v=B.V[d, k],
                Snl=B.Snl, Snr=B.Snr, Spl=B.Spl, Spr=B.Spr, gmax=B.GMAX[d], jgen=data.jgen[d])


def predict_state(model, data: Data, d, k, st: Stats):
    """Network state on the full grid for flat (device d, voltage index k): potentials [M, N], currents [M, N-1]."""
    M = d.numel()
    x = data.x[d]
    v = v_in(data, d, k, st)
    sn, sf = data.B.S[d].float(), data.sf[d].float()
    xn = x[:, None, :].expand(M, N, x.shape[1]).reshape(-1, x.shape[1])
    xf = x[:, None, :].expand(M, N - 1, x.shape[1]).reshape(-1, x.shape[1])
    phis, _, _, _ = model(sn.reshape(-1), xn, v[:, None].expand(M, N).reshape(-1), st.t_mean, st.t_std)
    _, jn, jp, _ = model(sf.reshape(-1), xf, v[:, None].expand(M, N - 1).reshape(-1), st.t_mean, st.t_std)
    phis = phis.double().reshape(M, N, 3)
    pot = [phis[..., c] * st.std[CH[c]] + st.mean[CH[c]] for c in range(3)]
    jg = data.jgen[d][:, None]
    return pot, jn.double().reshape(M, N - 1) * jg, jp.double().reshape(M, N - 1) * jg


def physics_terms(model, data, ids, st, n_dev):
    d = ids[:n_dev, None].expand(-1, W + 1).reshape(-1)
    k = data.idx[ids[:n_dev]].reshape(-1)
    pot, Jn, Jp = predict_state(model, data, d, k, st)
    r = phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=Jn, Jp=Jp, **state_args(data, d, k))
    return {t: torch.log1p(r[t] ** 2).mean() for t in PHYS_TERMS}


# ------------------------------------------------------------------ data loss (r2 form on the 500-node grid)
def data_terms(model, data: Data, st: Stats, ids, points, gen):
    B, K = len(ids), W + 1
    dev = data.B.S.device
    ni = torch.randint(0, N, (B, K, points), generator=gen, device=dev)
    fi = torch.randint(0, N - 1, (B, K, points), generator=gen, device=dev)
    d3 = ids[:, None, None]
    k3 = data.idx[ids][:, :, None]
    s = torch.cat((data.B.S[d3, ni], data.sf[d3, fi]), -1).float()
    x = data.x[ids][:, None, None, :].expand(B, K, 2 * points, data.x.shape[1])
    v = v_in(data, ids[:, None], data.idx[ids], st)[:, :, None].expand(B, K, 2 * points)
    phis, jn, jp, _ = model(s.reshape(-1), x.reshape(-1, x.shape[-1]), v.reshape(-1), st.t_mean, st.t_std)
    phis = phis.reshape(B, K, 2 * points, 3)
    jn, jp = jn.reshape(B, K, 2 * points), jp.reshape(B, K, 2 * points)
    out = {}
    for c in range(3):
        z = ((data.B.POT[d3, k3, ni, c] - st.mean[CH[c]]) / st.std[CH[c]]).float()
        out[CH[c]] = torch.mean((phis[..., :points, c] - z) ** 2)
    jg = data.jgen[ids][:, None, None]
    for name, pred, ref in (("jn", jn, data.B.JN), ("jp", jp, data.B.JP)):
        z = ((ref[d3, k3, fi] / jg - st.mean[name]) / st.std[name]).float()
        out[name] = torch.mean(((pred[..., points:] - st.mean[name]) / st.std[name] - z) ** 2)
    k2 = data.idx[ids]
    t_ref = ((data.B.JN[ids[:, None], k2] + data.B.JP[ids[:, None], k2]).mean(-1) / data.jgen[ids][:, None])
    t_z = model.t_head(torch.cat((data.x[ids][:, None, :].expand(B, K, data.x.shape[1]),
                                  v_in(data, ids[:, None], k2, st)[:, :, None]), -1)).squeeze(-1)
    out["T"] = torch.mean((t_z - ((t_ref - st.t_mean) / st.t_std).float()) ** 2)
    voc_z = torch.as_tensor((data.target[ids.cpu().numpy(), 1] - st.voc_mean) / st.voc_std,
                            dtype=torch.float32, device=dev)
    out["voc"] = torch.mean((model.voc(data.x[ids]).squeeze(-1) - voc_z) ** 2)
    return out


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(model, data: Data, st: Stats):
    """PCE/Voc/Jsc/FF from the predicted terminal current on a window placed by the predicted Voc (r2, no labels)."""
    D = data.B.D
    voc_hat = model.voc(data.x).squeeze(-1).double().cpu().numpy() * st.voc_std + st.voc_mean
    top = np.maximum(np.ceil(voc_hat / STEP_V - 1e-9).astype(int), W) + EXTRA
    volts = np.stack([np.r_[0, np.arange(t - W + 1 - EXTRA, t + 1)] * STEP_V for t in top])
    K = volts.shape[1]
    xv = data.x[:, None, :].expand(D, K, data.x.shape[1]).reshape(-1, data.x.shape[1])
    vv = torch.as_tensor((volts / st.v_max).reshape(-1), dtype=torch.float32, device=data.x.device)
    T = model.terminal(xv, vv, st.t_mean, st.t_std).double().reshape(D, K)
    J = (J0 * data.jgen[:, None] * T).cpu().numpy()
    pred = np.array([[pce.jv_summary(volts[d], J[d], data.p_in[d])[m] for m in METRICS] for d in range(D)])
    rep = {"no_crossing": int(np.sum(~np.isfinite(pred[:, 1])))}
    for i, m in enumerate(METRICS):
        ok = np.isfinite(pred[:, i])
        e = (pred[ok, i] - data.target[ok, i]) * UNIT[m]
        y = data.target[ok, i] * UNIT[m]
        rep[m] = {"mae": float(np.mean(np.abs(e))) if ok.any() else None,
                  "r2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)) if ok.sum() > 1 else None}
    return rep


@torch.no_grad()
def physics_report(data: Data, st: Stats, model=None, chunk=8):
    """Median / p95 |residual| per block on every device x window voltage; model=None gives the stored-data floor."""
    acc = {t: [] for t in PHYS_TERMS}
    for a in range(0, data.B.D, chunk):
        ids = torch.arange(a, min(a + chunk, data.B.D), device=data.B.S.device)
        d = ids[:, None].expand(-1, W + 1).reshape(-1)
        k = data.idx[ids].reshape(-1)
        if model is None:
            pot = [data.B.POT[d, k, :, c] for c in range(3)]
            Jn, Jp = data.B.JN[d, k], data.B.JP[d, k]
        else:
            pot, Jn, Jp = predict_state(model, data, d, k, st)
        r = phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=Jn, Jp=Jp, **state_args(data, d, k))
        for t in PHYS_TERMS:
            acc[t].append(r[t].abs().reshape(-1).cpu())
    out = {}
    for t in PHYS_TERMS:
        a = torch.cat(acc[t]).numpy()
        a = a[np.isfinite(a)]
        out[t] = {"median": float(np.median(a)), "p95": float(np.percentile(a, 95))}
    return out


# ------------------------------------------------------------------ training
def subset(tr: Data, frac, devs, seed=0):
    """Per-material random fraction of the train devices (fixed seed), never touching val/test."""
    if frac >= 1:
        return np.arange(tr.B.D)
    rng = np.random.default_rng(seed)
    mats = np.array([r.material for r, _, _ in devs])
    keep = []
    for m in MATERIALS:
        i = np.flatnonzero(mats == m)
        keep += list(rng.permutation(i)[:max(1, round(frac * len(i)))])
    return np.sort(np.array(keep))


def fit(args, tr, va, ids_np, st, out: Path, log):
    torch.manual_seed(args.seed)
    model = VMPNet(tr.x.shape[1], args.width, args.depth).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    genp = torch.Generator(device=args.device).manual_seed(args.seed + 1000)
    ids_all = torch.as_tensor(ids_np, device=args.device)
    lam = {k: 1.0 for k in DATA_TERMS + PHYS_TERMS}
    phys_on = args.arm == "phys"
    best, hist, t0 = math.inf, [], time.time()
    order = torch.empty(0, dtype=torch.long, device=args.device)
    for step in range(args.steps):
        if order.numel() < args.batch:
            order = torch.cat([order, ids_all[torch.randperm(len(ids_all), generator=gen, device=args.device)]])
        ids, order = order[:args.batch], order[args.batch:]
        terms = data_terms(model, tr, st, ids, args.points, gen)
        names = list(DATA_TERMS)
        if step == 0:
            g = weights.term_gradients(terms, model.parameters())
            nr = {k: float(np.linalg.norm(g[k].astype(np.float64))) for k in DATA_TERMS}
            ref = float(np.mean(list(nr.values())))
            lam.update({k: ref / nr[k] if nr[k] > 0 else 1.0 for k in DATA_TERMS})
        if phys_on and step >= args.phys_start:
            pt = physics_terms(model, tr, ids, st, args.phys_dev)
            terms.update(pt)
            names += list(PHYS_TERMS)
            if (step - args.phys_start) % 200 == 0:
                g = weights.term_gradients(terms, model.parameters())
                nr = {k: float(np.linalg.norm(g[k].astype(np.float64))) for k in names}
                ref = float(np.mean([lam[k] * nr[k] for k in DATA_TERMS]))
                lam.update({k: ref / nr[k] if nr[k] > 0 else 0.0 for k in PHYS_TERMS})
        loss = sum(lam[k] * terms[k] for k in names)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}: " + str({k: float(terms[k]) for k in names}))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        done = step + 1
        if done % args.eval_every == 0 or done == args.steps:
            model.eval()
            rep = evaluate(model, va, st)
            model.train()
            pce_mae = rep["pce"]["mae"] if rep["pce"]["mae"] is not None else math.inf
            hist.append({"step": done, **{k: float(terms[k]) for k in names}, **{f"lam_{k}": lam[k] for k in names},
                         **{f"val_{m}_mae": rep[m]["mae"] for m in METRICS}, "no_crossing": rep["no_crossing"]})
            if pce_mae < best:
                best = pce_mae
                torch.save({"model": model.state_dict(), "step": done, "stats": st.as_dict()}, out / "best.pt")
            log(f"[{args.arm}/{args.frac:g}] step {done}/{args.steps} " +
                " ".join(f"{k}={float(terms[k]):.3g}" for k in names) +
                " | val " + " ".join(f"{m}={rep[m]['mae']}" for m in METRICS) +
                f" nc={rep['no_crossing']} ({time.time() - t0:.0f}s)")
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    return model


def self_test(tr: Data, st: Stats, log):
    """The stored dPV state as the prediction must give every physics residual at the data floor (can fail)."""
    floor = physics_report(tr, st, None)
    log("[self_test] stored-state residuals on train windows: " + json.dumps(floor))
    lim = {"cont": 1e-3, "pois": 1e-6, "sg": 1e-6, "bc": 1e-3}
    bad = {t: floor[t]["p95"] for t in PHYS_TERMS if not floor[t]["p95"] <= lim[t]}
    if bad:
        raise AssertionError(f"self-test failed, stored state is not at the floor: {bad}")
    net = VMPNet(5, 16, 2).double()
    s = torch.tensor([0.0, 0.3, 1.0], dtype=torch.float64)
    _, jn, jp, T = net(s, torch.randn(1, 5, dtype=torch.float64).expand(3, 5), torch.full((3,), .7, dtype=F64), .4, .2)
    assert torch.allclose(jn + jp, T) and abs(float(jn[2])) < 1e-15 and abs(float(jp[0])) < 1e-15
    log("[self_test] PASS")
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
    p.add_argument("--phys-dev", type=int, default=4)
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

    devs_tr, specs = load_split(args.data, "train")
    tr = Data(devs_tr, args.device)
    ids = subset(tr, args.frac, devs_tr)
    st = Stats(tr, torch.as_tensor(ids, device=args.device))
    log(f"arm={args.arm} frac={args.frac} train devices {len(ids)}/{tr.B.D} steps={args.steps} "
        f"phys_start={args.phys_start} scales {json.dumps(st.as_dict())}")
    floor = self_test(tr, st, log)
    if args.self_test_only:
        return
    va = Data(load_split(args.data, "val", specs)[0], args.device)
    model = fit(args, tr, va, ids, st, args.out, log)
    ck = torch.load(args.out / "best.pt", map_location=args.device)
    model.load_state_dict(ck["model"])
    model.eval()
    res = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "best_step": ck["step"], "train_floor": floor,
           "val": evaluate(model, va, st), "val_physics": physics_report(va, st, model),
           "val_floor": physics_report(va, st, None)}
    if not args.smoke:
        te = Data(load_split(args.data, "test", specs)[0], args.device)
        res["test"] = evaluate(model, te, st)
        res["test_physics"] = physics_report(te, st, model)
    (args.out / "results.json").write_text(json.dumps(res, indent=1))
    log("FINAL " + json.dumps({k: res[k] for k in res if k in ("best_step", "val", "test")}))
    log("VMP3 DONE")


if __name__ == "__main__":
    main()
