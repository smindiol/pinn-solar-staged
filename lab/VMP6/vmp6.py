"""VMP6 (VMP5 DECISION_res step 2): no T head; the terminal current comes from the predicted state by charge balance.
  T_phys = sum_{i=1}^{N-2} ave_dx_i (G_i - R_i(phi, phi_n, phi_p)) / Jgen      (deltapv interior continuity summed,
  Jn(last face) = 0 = Snr, Jp(first face) = 0 = Spl; exact on stored states: 1.5e-4 rel, 0.0008 pp, tphys_check.json)
  jn = (FL - s)/(FL - F0) T_phys + (s - F0)(FL - s) u,   jp = T_phys - jn     (jn + jp = T_phys on every face)
Outputs phi, phi_n, phi_p, Jn, Jp (guide rule 12); potentials decoded as VMP5 (hard phi edges, asinh + tanh bounds,
phi_p <= 0). Robin offsets cn, cp need the contact currents, which need T_phys, which needs the potentials: one fixed-
point pass (decode with cn = cp = 0 -> T0 -> cn, cp -> decode -> T_phys); the residual mismatch is reported (bc rows).
Loss: potentials in the VMP5 scaled spaces, jn/jp z-scores on all faces (they carry T_phys, so their error reaches the
potentials through R), V_mp head; no T term. Full 500-node grid per state (T_phys needs every node).
Operator 2026-11-18: 600 steps, progress line every 50 steps, PCE MAE plus relative error. Warm start from VMP5 best.pt
of the data arm (profile + V_mp head; t_head dropped) so 600 steps measure what training with T_phys adds to the
post-hoc 0.0355 pp. Val only; test never read."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VMP5"))
import vmp5 as v5  # noqa: E402
from Staged_PINN_Solar import weights  # noqa: E402

v4, v3 = v5.v4, v5.v3
dd, N, K = v3.dd, v5.N, v5.K
DATA_TERMS = ("phi", "phi_n", "phi_p", "jn", "jp", "vmp")


class VMP6Net(nn.Module):
    """VMP4Net without the T head: profile (q_phi, q_n, q_p, u) and the V_mp head; inputs centred to [-1, 1]."""

    def __init__(self, n_dev, width=384, depth=4):
        super().__init__()
        self.profile = v4.mlp(n_dev + 2, width, depth, 4)
        self.voc_net = v4.mlp(n_dev, width, max(2, depth // 2), 1)

    def voc(self, x):
        return self.voc_net(2 * x - 1)

    def raw(self, s, x, vin):
        return self.profile(torch.cat((2 * s[:, None] - 1, 2 * x - 1, 2 * vin[:, None] - 1), 1))


def cell(data, d):
    """Material arrays [M, 1], grid, generation for flat device ids d (v3.state_args without the voltage)."""
    a = v3.state_args(data, d, torch.zeros_like(d))
    return a["m"], a["XD"], a["G"]


def t_phys(data, d, pot):
    m, XD, G = cell(data, d)
    dx = XD[:, 1:] - XD[:, :-1]
    ave = (dx[:, :-1] + dx[:, 1:]) / 2
    R = dd.recombination(m, dd.n_density(m, pot[0], pot[1]), dd.p_density(m, pot[0], pot[2]))
    return (ave * (G - R)[:, 1:-1]).sum(-1) / data.jgen[d]


def state6(model, data, d, v, st):
    """Flat states (device d [M], dimensionless voltage v [M] double) -> (pot [3 x [M, N]], Jn, Jp [M, N-1], T [M], dT0)."""
    B = data.B
    M = d.numel()
    x = data.x[d]
    vin = (v * v3.VTH / st.v_max).float()
    sn, sf = B.S[d], data.sf[d]
    xn = x[:, None, :].expand(M, N, x.shape[1]).reshape(-1, x.shape[1])
    xf = x[:, None, :].expand(M, N - 1, x.shape[1]).reshape(-1, x.shape[1])
    q = model.raw(sn.float().reshape(-1), xn, vin[:, None].expand(M, N).reshape(-1)).reshape(M, N, 4)[..., :3]
    u = model.raw(sf.float().reshape(-1), xf, vin[:, None].expand(M, N - 1).reshape(-1)).reshape(M, N - 1, 4)[..., 3]
    phi0, phiL, vv = B.PHI0[d, None], B.PHIL[d, None], v[:, None]
    zero = torch.zeros_like(vv)
    T0 = t_phys(data, d, v5.decode(q, sn, phi0, phiL, vv, zero, zero, st))
    jg = data.jgen[d]
    cn, cp = v5.robin5(data, d, T0 * jg, T0 * jg, v)
    pot = v5.decode(q, sn, phi0, phiL, vv, cn[:, None], cp[:, None], st)
    T = t_phys(data, d, pot)
    jn = (v4.FL - sf) / (v4.FL - v4.F0) * T[:, None] + (sf - v4.F0) * (v4.FL - sf) * u.double()
    jp = T[:, None] - jn
    return pot, jn * jg[:, None], jp * jg[:, None], T, (T - T0).abs().detach(), q


def batch_terms(model, data, st, ids, phys_dev, physics):
    B = data.B
    d = ids[:, None].expand(-1, K).reshape(-1)
    k = data.idx[ids].reshape(-1)
    v = B.V[d, k]
    pot, Jn, Jp, T, _, q = state6(model, data, d, v, st)
    s, phi0, phiL, vv, cn_st, cp_st = v5.stored_window(data, ids)
    rs = lambda a: a.reshape(len(ids) * K, *a.shape[2:]) if a.dim() > 2 else a  # noqa: E731
    sM = B.S[d]
    tgt = v5.encode(B.POT[d, k], sM, B.PHI0[d, None], B.PHIL[d, None], v[:, None],
                    cn_st.reshape(-1, 1), cp_st.reshape(-1, 1), st)
    pred = v5.scaled_potentials(q, sM, v[:, None], cp_st.reshape(-1, 1), st)
    terms = {n: (p - t).square().mean().float() for n, p, t in zip(("phi", "phi_n", "phi_p"), pred, tgt)}
    jg = data.jgen[d][:, None]
    for n, J, ref in (("jn", Jn, B.JN), ("jp", Jp, B.JP)):
        terms[n] = (((J - ref[d, k]) / jg) / st.std[n]).square().mean().float()
    vmp_z = torch.as_tensor((data.vmp[ids.cpu().numpy()] - st.vmp_mean) / st.vmp_std, dtype=torch.float32,
                            device=ids.device)
    terms["vmp"] = (model.voc(data.x[ids]).squeeze(-1) - vmp_z).square().mean()
    if physics:
        n = phys_dev * K
        r = v3.phys_residuals(phi=pot[0][:n], phin=pot[1][:n], phip=pot[2][:n], Jn=Jn[:n], Jp=Jp[:n],
                              **v3.state_args(data, d[:n], k[:n]))
        terms.update({t: torch.log1p(r[t] ** 2).mean().float() for t in v3.PHYS_TERMS})
    return terms


@torch.no_grad()
def evaluate6(model, data, st, chunk=40):
    """PCE on the window placed by the V_mp head (no labels) and on the stored (oracle) window, from T_phys."""
    D = data.B.D
    vmp_hat = model.voc(data.x).squeeze(-1).double().cpu().numpy() * st.vmp_std + st.vmp_mean
    lo = np.maximum(1, np.rint(vmp_hat / v5.STEP_V) - 6)
    out = {}
    for name, volts in (("pred", (lo[:, None] + np.arange(K)) * v5.STEP_V), ("oracle", data.window_volts)):
        T, dT, bcmax = [], [], 0.0
        for a in range(0, D, chunk):
            ids = torch.arange(a, min(a + chunk, D), device=data.x.device)
            d = ids[:, None].expand(-1, K).reshape(-1)
            v = torch.as_tensor(volts[a:a + len(ids)].reshape(-1) / v3.VTH, dtype=torch.float64, device=d.device)
            pot, Jn, Jp, Tc, dTc, _ = state6(model, data, d, v, st)
            T.append(Tc)
            dT.append(dTc)
            if name == "oracle":
                k = data.idx[ids].reshape(-1)
                r = v3.phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=Jn, Jp=Jp, **v3.state_args(data, d, k))
                bcmax = max(bcmax, float(r["bc"].abs().max()))
        T = torch.cat(T).reshape(D, K)
        J = (v3.J0 * data.jgen[:, None] * T).cpu().numpy()
        _, pce_hat = v5.window_power(volts, J, data.p_in)
        ref = data.target[:, 0]
        e = (pce_hat - ref) * v3.UNIT["pce"]
        rel = 100 * np.abs(pce_hat - ref) / ref
        out[name] = {"mae_pp": float(np.abs(e).mean()), "bias_pp": float(e.mean()), "p95_pp": float(np.percentile(np.abs(e), 95)),
                     "max_pp": float(np.abs(e).max()), "rel_mean_pct": float(rel.mean()), "rel_p95_pct": float(np.percentile(rel, 95)),
                     "rel_max_pct": float(rel.max()), "within_1pct": float((rel <= 1).mean()),
                     "T_fixed_point_gap_max": float(torch.cat(dT).max())}
        if name == "oracle":
            out[name]["bc_rows_max_abs"] = bcmax
    out["vmp_mae_mV"] = float(np.abs(vmp_hat - data.vmp).mean() * 1e3)
    return out


def line(arm, step, steps, ev, terms, t0, best=False):
    p, o = ev["pred"], ev["oracle"]
    return (f"[{arm}] {step}/{steps} | PCE MAE {p['mae_pp']:.4f} pp (bias {p['bias_pp']:+.4f}, p95 {p['p95_pp']:.3f}, "
            f"max {p['max_pp']:.3f}) | rel err mean {p['rel_mean_pct']:.3f}% p95 {p['rel_p95_pct']:.2f}% "
            f"max {p['rel_max_pct']:.2f}% | <=1%: {100 * p['within_1pct']:.1f}% of devices | oracle {o['mae_pp']:.4f} pp "
            f"| Vmp {ev['vmp_mae_mV']:.2f} mV | ref VMP5 T-head 0.0616, post-hoc T_phys 0.0355 pp"
            + (" | " + " ".join(f"{n}={float(x):.3g}" for n, x in terms.items()) if terms else "")
            + f" ({time.time() - t0:.0f}s)" + (" *best" if best else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("data", "phys"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path.home() / "smindiola/data/base_fixed")
    ap.add_argument("--init", type=Path, default=Path.home() / "smindiola/runs/results/VMP5/data/best.pt")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--phys-dev", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.47e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    logf = open(args.out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    devs, specs = v3.load_split(args.data, "train")
    tr = v5.Data5(devs, dev)
    del devs
    va = v5.Data5(v3.load_split(args.data, "val", specs)[0], dev)
    ck = torch.load(args.init, map_location=dev)
    st = v5.Stats5.__new__(v5.Stats5)
    st.__dict__.update(ck["stats"])                       # same train-only scales as the warm-start network
    model = VMP6Net(tr.x.shape[1]).to(dev)
    missing = model.load_state_dict({k_: w for k_, w in ck["model"].items() if not k_.startswith("t_head")}, strict=True)
    log(f"arm={args.arm} steps={args.steps} batch={args.batch} lr={args.lr} init={args.init} (step {ck['step']}) {missing}")

    # self-test: T_phys on stored states reproduces the stored terminal current; contact rows of the network state
    with torch.no_grad():
        d = torch.arange(va.B.D, device=dev)[:, None].expand(-1, K).reshape(-1)
        k = va.idx.reshape(-1)
        Ts = t_phys(va, d, [va.B.POT[d, k, :, c] for c in range(3)])
        Tr = (va.B.JN[d, k] + va.B.JP[d, k]).mean(-1) / va.jgen[d]
        rel = float(((Ts - Tr).abs() / Tr.abs()).max())
        log(f"[self_test] stored T_phys vs stored T, max rel err {rel:.2e}")
        assert rel < 1e-3, rel
    phys_start = args.steps // 3
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    warm = 50                                            # linear warm-up: a fresh Adam on a converged net jumped 0.035 -> 0.063 pp in 3 steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * (
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(i, args.steps) / args.steps))))
    model.eval()
    ev = evaluate6(model, va, st)
    model.train()
    log(line(args.arm, 0, args.steps, ev, {}, time.time()))
    log(f"[self_test] oracle contact rows max {ev['oracle']['bc_rows_max_abs']:.2e}, "
        f"fixed-point T gap max {ev['oracle']['T_fixed_point_gap_max']:.2e}")
    hist, best, lam, order, t0 = [{"step": 0, **ev}], math.inf, {}, torch.empty(0, dtype=torch.long, device=dev), time.time()
    for step in range(args.steps):
        while order.numel() < args.batch:
            order = torch.cat((order, torch.randperm(tr.B.D, generator=gen, device=dev)))
        ids, order = order[:args.batch], order[args.batch:]
        physics = args.arm == "phys" and step >= phys_start
        terms = batch_terms(model, tr, st, ids, args.phys_dev, physics)
        if not all(bool(torch.isfinite(t_)) for t_ in terms.values()):
            raise FloatingPointError(f"nonfinite term at step {step + 1}: {({n: float(t_) for n, t_ in terms.items()})}")
        cal = physics and (step - phys_start) % 50 == 0
        if step == 0 or cal:
            g = weights.term_gradients(terms, model.parameters())
            nr = {n: float(np.linalg.norm(g[n].astype(np.float64))) for n in terms}
            if step == 0:
                ref = float(np.mean([nr[n] for n in DATA_TERMS]))
                lam.update({n: ref / nr[n] if nr[n] > 0 else 1.0 for n in DATA_TERMS})
            if cal:
                ref = float(np.mean([lam[n] * nr[n] for n in DATA_TERMS]))
                lam.update({n: ref / nr[n] if nr[n] > 0 else 0.0 for n in v3.PHYS_TERMS})
        loss = sum(lam[n] * t_ for n, t_ in terms.items())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        done = step + 1
        if done % args.every == 0 or done == args.steps:
            model.eval()
            ev = evaluate6(model, va, st)
            model.train()
            score = ev["pred"]["mae_pp"]
            imp = done >= phys_start and score < best
            if imp:
                best = score
                torch.save({"model": model.state_dict(), "step": done, "stats": st.as_dict()}, args.out / "best.pt")
            hist.append({"step": done, **ev, "terms": {n: float(t_) for n, t_ in terms.items()}})
            log(line(args.arm, done, args.steps, ev, terms, t0, imp))
    (args.out / "history.json").write_text(json.dumps(hist, indent=1))
    log(f"[{args.arm}] VMP6 DONE best val PCE MAE {best:.4f} pp")


if __name__ == "__main__":
    main()
