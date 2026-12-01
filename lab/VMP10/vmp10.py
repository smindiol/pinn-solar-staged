"""VMP10 (DECISION.md): per-physics-term multipliers on the VMP9 T-blind model.

Model (VMP6, reused): profile net (s, x_dev, V) -> q_phi, q_n, q_p, u; V_mp head. Potentials decoded with the contact
rows exact, asinh + tanh bounds, phi_p <= 0. T_phys = sum_i ave_dx_i (G_i - R_i)/Jgen (no T head);
jn = l(s) T_phys + b(s) u, jp = T_phys - jn, l = (FL - s)/(FL - F0), b = (s - F0)(FL - s).

T-blind loss (the network never receives the stored terminal current):
  phi, phi_n, phi_p : scaled spaces of VMP5, targets encoded with cn = cp = 0 (no stored contact current)
  ushape            : b(s) u  vs  jn_st/Jgen - l(s) T_st   (the T level removed; gradient never reaches T_phys)
  vmp               : V_mp head (separate net)
  physics (phys arm): pois, sg, cont = mean log1p(r^2) of the deltapv discrete rows on phys_dev devices
  bc                : monitored only (exact by construction, guide rule 14)
  T_phys vs stored T: metric only.
Weights: lambda_k = mean_DATA |g_j| / |g_k| for every active term, set at step 0, then EMA 0.1
every cal_every steps, bounded [1e-3, 1e4]. Physics warm-in w = 0.05 -> 1 over the first `warm` steps.
The comparison builds on E9f's periodic gradient-norm recalibration and VMP9's discrete T-blind window protocol.
The inner-val Pareto search scales only the physics losses after calibration and repeats no E-series experiment.
Model scales are fit on the training partition. Test is never read."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from make_inner_split import fixed_root, read_membership, train_attributes

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VMP6"))
import vmp6 as v6  # noqa: E402
from Staged_PINN_Solar import data_m  # noqa: E402

v5, v4, v3 = v6.v5, v6.v4, v6.v3
dd, N, K = v3.dd, v5.N, v5.K
DATA = ("phi", "phi_n", "phi_p", "ushape", "vmp")
PHYS = ("pois", "sg", "cont")
LAM_MIN, LAM_MAX = 1e-3, 1e4
MIN_EPOCHS = 300


def ell(s):
    return (v4.FL - s) / (v4.FL - v4.F0)


def bub(s):
    return (s - v4.F0) * (v4.FL - s)


class Stats8(v5.Stats5):
    """VMP5 train scales; the phi_n / phi_p bounds and the ushape scale computed without stored contact currents."""

    def __init__(self, tr, ids):
        super().__init__(tr, ids)
        B = tr.B
        d, k = ids[:, None], tr.idx[ids]
        s, phi0, phiL, v, _, _ = v5.stored_window(tr, ids)
        zero = torch.zeros_like(v)
        _, zn, zp = v5.encode(B.POT[d, k], s, phi0, phiL, v, zero, zero, self)
        self.Zn = 1.1 * float(zn.abs().max())
        self.Zp_neg = 1.1 * float(-zp.min())
        y = ushape_target(tr, d.expand_as(k).reshape(-1), k.reshape(-1))
        self.us_mean, self.us_std = float(y.mean()), float(y.std())


def ushape_target(data, d, k):
    B = data.B
    jg = data.jgen[d][:, None]
    t_st = ((B.JN[d, k] + B.JP[d, k]).mean(-1))[:, None] / jg
    return B.JN[d, k] / jg - ell(data.sf[d]) * t_st


def state8(model, data, d, v, st):
    """VMP6 state6 plus the face profile u; returns pot, Jn, Jp, T_phys, u (faces)."""
    B = data.B
    M = d.numel()
    x = data.x[d]
    vin = (v * v3.VTH / st.v_max).float()
    sf = data.sf[d]
    xf = x[:, None, :].expand(M, N - 1, x.shape[1]).reshape(-1, x.shape[1])
    pot, Jn, Jp, T, _, q = v6.state6(model, data, d, v, st)
    u = model.raw(sf.float().reshape(-1), xf, vin[:, None].expand(M, N - 1).reshape(-1)).reshape(M, N - 1, 4)[..., 3]
    return pot, Jn, Jp, T, u.double(), q


def terms8(model, data, st, ids, phys_dev, with_phys):
    B = data.B
    d = ids[:, None].expand(-1, K).reshape(-1)
    k = data.idx[ids].reshape(-1)
    v = B.V[d, k]
    pot, Jn, Jp, T, u, q = state8(model, data, d, v, st)
    sM = B.S[d]
    zero = torch.zeros_like(v)[:, None]
    tgt = v5.encode(B.POT[d, k], sM, B.PHI0[d, None], B.PHIL[d, None], v[:, None], zero, zero, st)
    pred = v5.scaled_potentials(q, sM, v[:, None], zero, st)
    out = {n: (p - t).square().mean().float() for n, p, t in zip(("phi", "phi_n", "phi_p"), pred, tgt)}
    us_pred = (bub(data.sf[d]) * u - st.us_mean) / st.us_std
    us_tgt = (ushape_target(data, d, k) - st.us_mean) / st.us_std
    out["ushape"] = (us_pred - us_tgt).square().mean().float()
    vmp_z = torch.as_tensor((data.vmp[ids.cpu().numpy()] - st.vmp_mean) / st.vmp_std, dtype=torch.float32,
                            device=ids.device)
    out["vmp"] = (model.voc(data.x[ids]).squeeze(-1) - vmp_z).square().mean()
    n = phys_dev * K
    r = v3.phys_residuals(phi=pot[0][:n], phin=pot[1][:n], phip=pot[2][:n], Jn=Jn[:n], Jp=Jp[:n],
                          **v3.state_args(data, d[:n], k[:n]))
    bc = float(r["bc"].abs().max())
    if with_phys:
        out.update({t: torch.log1p(r[t] ** 2).mean().float() for t in PHYS})
    return out, bc, T


@torch.no_grad()
def evaluate8(model, data, st, chunk=40):
    ev = v6.evaluate6(model, data, st, chunk)               # PCE on predicted and stored windows from T_phys
    D = data.B.D
    trel, res = [], {t: [] for t in ("pois", "sg", "cont", "bc")}
    for a in range(0, D, chunk):
        ids = torch.arange(a, min(a + chunk, D), device=data.x.device)
        d = ids[:, None].expand(-1, K).reshape(-1)
        k = data.idx[ids].reshape(-1)
        pot, Jn, Jp, T, _, _ = state8(model, data, d, data.B.V[d, k], st)
        t_st = (data.B.JN[d, k] + data.B.JP[d, k]).mean(-1) / data.jgen[d]
        trel.append(((T - t_st).abs() / t_st.abs()).cpu())
        r = v3.phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=Jn, Jp=Jp, **v3.state_args(data, d, k))
        for t in res:
            res[t].append(r[t].abs().reshape(-1).cpu())
    trel = torch.cat(trel).numpy()
    ev["T_rel_err"] = {"median": float(np.median(trel)), "p95": float(np.percentile(trel, 95))}
    ev["residual_median"] = {t: float(torch.cat(x).median()) for t, x in res.items()}
    return ev


def flat_grads(terms, params):
    g = v6.weights.term_gradients(terms, params)
    return {k: x.astype(np.float64) for k, x in g.items()}


def self_test(model, tr, va, st, args, log):
    B = tr.B
    ids = torch.arange(B.D, device=B.S.device)
    d, k = ids[:, None], tr.idx
    s, phi0, phiL, v, _, _ = v5.stored_window(tr, ids)
    zero = torch.zeros_like(v)
    z = v5.encode(B.POT[d, k], s, phi0, phiL, v, zero, zero, st)
    std = {n: float(t.std()) for n, t in zip(("phi", "phi_n", "phi_p"), z)}
    dflat, kflat = d.expand_as(k).reshape(-1), k.reshape(-1)
    std["ushape"] = float(((ushape_target(tr, dflat, kflat) - st.us_mean) / st.us_std).std())
    std["vmp"] = float(((tr.vmp - st.vmp_mean) / st.vmp_std).std())
    log(f"[self_test] train target std {json.dumps({n: round(x, 4) for n, x in std.items()})}")
    assert all(0.5 <= x <= 2 for x in std.values()), std
    with torch.no_grad():
        dv = torch.arange(va.B.D, device=B.S.device)[:, None].expand(-1, K).reshape(-1)
        kv = va.idx.reshape(-1)
        Ts = v6.t_phys(va, dv, [va.B.POT[dv, kv, :, c] for c in range(3)])
        Tr = (va.B.JN[dv, kv] + va.B.JP[dv, kv]).mean(-1) / va.jgen[dv]
        rel = float(((Ts - Tr).abs() / Tr.abs()).max())
    log(f"[self_test] stored T_phys vs stored T max rel err {rel:.2e}")
    assert rel < 1e-3, rel
    ids8 = torch.arange(8, device=B.S.device)
    terms, bc, T = terms8(model, tr, st, ids8, 8, True)
    gT = torch.autograd.grad(terms["ushape"], T, retain_graph=True, allow_unused=True)[0]
    gt = 0.0 if gT is None else float(gT.abs().max())
    log(f"[self_test] d(ushape)/d(T_phys) max {gt:.1e}; contact rows of the initial net max {bc:.1e}")
    assert gt == 0.0 and bc < 1e-6, (gt, bc)
    with torch.no_grad():
        dd8 = ids8[:, None].expand(-1, K).reshape(-1)
        pot, _, _, _, _, _ = state8(model, tr, dd8, B.V[dd8, tr.idx[ids8].reshape(-1)], st)
    log(f"[self_test] max phi_p of the initial net {float(pot[2].max()):.3f} kT")
    assert float(pot[2].max()) <= 1e-9
    names = DATA + (PHYS if args.arm != "data" else ())
    for n in names:
        assert float(terms[n]) > 0, f"term {n} is identically zero"
    return {"target_std": std, "stored_T_rel": rel, "dushape_dT": gt, "bc0": bc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("data", "phys"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=fixed_root())
    ap.add_argument("--inner-split", type=Path)
    ap.add_argument("--init", type=Path, help="warm start: model weights from this checkpoint (DECISION D7)")
    for name in PHYS:
        ap.add_argument(f"--m-{name}", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=MIN_EPOCHS,
                    help="derive steps from train size and batch size (default 300)")
    ap.add_argument("--steps", type=int, default=0, help="overrides the epoch-derived step budget when positive")
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--cal-every", type=int, default=50)
    ap.add_argument("--eligible", type=float, default=0.4, help="fraction of steps before checkpoints count")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--phys-dev", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    m = {name: getattr(args, f"m_{name}") for name in PHYS}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    logf = open(args.out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    if args.inner_split is None:
        devs, specs = v3.load_split(args.data, "train")
        tr = v5.Data5(devs, dev)
        del devs
        va = v5.Data5(v3.load_split(args.data, "val", specs)[0], dev)
    else:
        attrs = train_attributes(args.data)
        train_uids, val_uids = read_membership(args.inner_split, attrs.keys())
        specs = data_m.xi_specs([attrs[uid] for uid in sorted(train_uids)])
        devs, _ = v3.load_split(args.data, "train", specs)
        tr = v5.Data5([row for row in devs if row[0].uid in train_uids], dev)
        va = v5.Data5([row for row in devs if row[0].uid in val_uids], dev)
        del devs
    st = Stats8(tr, torch.arange(tr.B.D, device=dev))
    steps = args.steps or math.ceil(args.epochs * tr.B.D / args.batch)
    warm = min(500, steps // 10)
    eligible_from = round(args.eligible * steps)
    log(json.dumps({**{k_: str(x) for k_, x in vars(args).items()}, "steps": steps, "warm": warm,
                    "eligible_from": eligible_from, "n_train": tr.B.D, "n_val": va.B.D}))
    torch.manual_seed(args.seed)
    model = v6.VMP6Net(tr.x.shape[1]).to(dev)
    if args.init is not None:
        # Warm start (DECISION D7): weights only; Adam, schedule, warm-in and lambda calibration start fresh as usual.
        init = torch.load(args.init, map_location=dev)
        cur = st.as_dict()
        for key, old in init["stats"].items():
            if isinstance(old, (int, float, torch.Tensor)):
                a = torch.as_tensor(old, dtype=torch.float64).cpu()
                b = torch.as_tensor(cur[key], dtype=torch.float64).cpu()
                if a.shape != b.shape or not torch.allclose(a, b, rtol=1e-6, atol=1e-9):
                    raise ValueError(f"--init normalisation statistic {key} differs from this training set")
        model.load_state_dict(init["model"])
        log(f"[init] weights from {args.init} (step {init['step']})")
    params = list(model.parameters())
    voc_params = list(model.voc_net.parameters())
    voc_param_ids = {id(p) for p in voc_params}
    profile_params = [p for p in params if id(p) not in voc_param_ids]
    checks = self_test(model, tr, va, st, args, log)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * (
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps))))
    with_phys = args.arm != "data"
    active = DATA + (PHYS if with_phys else ())
    lam = {}
    calibrations, clip_norms = [], []
    best, best_step, bad, hist, t0 = math.inf, 0, 0, [], time.time()
    order = torch.empty(0, dtype=torch.long, device=dev)
    for step in range(steps):
        while order.numel() < args.batch:
            order = torch.cat((order, torch.randperm(tr.B.D, generator=gen, device=dev)))
        ids, order = order[:args.batch], order[args.batch:]
        terms, bc, _ = terms8(model, tr, st, ids, args.phys_dev, with_phys)
        if not all(bool(torch.isfinite(t_)) for t_ in terms.values()):
            raise FloatingPointError(f"nonfinite term at step {step + 1}: {({n: float(t_) for n, t_ in terms.items()})}")
        w = {n: (min(1.0, 0.05 + 0.95 * step / warm) if n in PHYS else 1.0) for n in active}
        if step % args.cal_every == 0:
            g = flat_grads(terms, params)
            nr = {n: float(np.linalg.norm(g[n])) for n in active}
            if min(nr.values()) <= 0:
                raise FloatingPointError(f"zero gradient norm at step {step + 1}: {nr}")
            ref = float(np.mean([nr[n] for n in DATA]))
            hat = {n: min(max(ref / nr[n], LAM_MIN), LAM_MAX) for n in active}
            lam = hat if step == 0 else {n: min(max(0.9 * lam[n] + 0.1 * hat[n], LAM_MIN), LAM_MAX) for n in active}
            if step == 0:
                log(f"[self_test] step-0 gradient norms {json.dumps({n: float('%.3g' % nr[n]) for n in active})}; "
                    f"lambdas {json.dumps({n: float('%.3g' % lam[n]) for n in active})}")
            group_norm = {
                "data": float(np.linalg.norm(sum(lam[n] * w[n] * g[n] for n in DATA))),
                "phys": float(np.linalg.norm(sum(m[n] * lam[n] * w[n] * g[n] for n in PHYS))) if with_phys else 0.0,
            }
            calibrations.append({"step": step + 1, "group_norm": group_norm})
            del g
        loss = sum(m.get(n, 1.0) * lam[n] * w[n] * terms[n] for n in active)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        voc_norm = torch.nn.utils.clip_grad_norm_(voc_params, 1.0, error_if_nonfinite=True)
        profile_norm = torch.nn.utils.clip_grad_norm_(profile_params, 1.0, error_if_nonfinite=True)
        clip_norms.append(torch.stack((voc_norm, profile_norm)))
        opt.step()
        sched.step()
        done = step + 1
        if done % args.every == 0 or done == steps:
            model.eval()
            ev = evaluate8(model, va, st)
            model.train()
            p = ev["pred"]
            score = p["mae_pp"] / (v3.UNIT["pce"] * st.pce_std) + 0.2 * ev["vmp_mae_mV"] / (1e3 * st.vmp_std)
            imp = done >= eligible_from and score < best
            if imp:
                best, best_step, bad = score, done, 0
                torch.save({"model": model.state_dict(), "step": done, "stats": st.as_dict(), "val": ev}, args.out / "best.pt")
            elif done >= eligible_from:
                bad += 1
            rm = ev["residual_median"]
            norms = torch.stack(clip_norms).cpu()
            clip = {name: {"mean_norm": float(group.mean()), "clipped_fraction": float((group > 1.0).float().mean())}
                    for name, group in zip(("voc_net", "profile"), norms.T)}
            hist.append({"step": done, "val": ev, "lam": dict(lam), "w": w, "m": m,
                         "terms": {n: float(t_) for n, t_ in terms.items()}, "bc_batch": bc,
                         "clip": clip, "calibrations": calibrations})
            calibrations, clip_norms = [], []
            (args.out / "history.json").write_text(json.dumps({"self_test": checks, "hist": hist}, indent=1))
            clip_line = " ".join(f"{n}={x['mean_norm']:.2g}/{x['clipped_fraction']:.0%}" for n, x in clip.items())
            log(f"[{args.arm}] {done}/{steps} | PCE MAE {p['mae_pp']:.4f} pp (bias {p['bias_pp']:+.4f}, max {p['max_pp']:.3f})"
                f" | rel err mean {p['rel_mean_pct']:.3f}% p95 {p['rel_p95_pct']:.2f}% max {p['rel_max_pct']:.2f}%"
                f" | <=1%: {100 * p['within_1pct']:.1f}% | T_phys rel err med {ev['T_rel_err']['median']:.2e}"
                f" | Vmp {ev['vmp_mae_mV']:.2f} mV | res med pois {rm['pois']:.2e} sg {rm['sg']:.2e} cont {rm['cont']:.2e}"
                f" bc {rm['bc']:.1e} | lam " + " ".join(f"{n}={lam[n]:.2g}" for n in active)
                + f" | clip {clip_line} ({time.time() - t0:.0f}s)" + (" *best" if imp else ""))
            if bad >= args.patience:
                log(f"[{args.arm}] early stop at {done}: no improvement for {bad} evals")
                break
    (args.out / "history.json").write_text(json.dumps({"self_test": checks, "hist": hist}, indent=1))
    torch.save({"model": model.state_dict(), "step": done, "stats": st.as_dict(), "lam": lam}, args.out / "last.pt")
    if best_step:
        ck = torch.load(args.out / "best.pt", map_location=dev)
        pv = ck["val"]["pred"]
        residuals = [ck["val"]["residual_median"][name] for name in PHYS]
        geomean = 0.0 if 0.0 in residuals else math.exp(sum(math.log(r) for r in residuals) / len(residuals))
        objective = {"pce_mae_pp": pv["mae_pp"], "res_geomean": geomean, "m": m, "arm": args.arm}
        final = {"best_step": ck["step"], "window": ck["val"], "m": m, "objective": objective}
        (args.out / "final.json").write_text(json.dumps(final, indent=1))
        log(f"[{args.arm}] VMP10 DONE best step {best_step} | PCE MAE {pv['mae_pp']:.4f} pp | rel err mean "
            f"{pv['rel_mean_pct']:.3f}% max {pv['rel_max_pct']:.2f}% | T_phys rel err med {ck['val']['T_rel_err']['median']:.2e}")
    else:
        log(f"[{args.arm}] VMP10 DONE (no eligible checkpoint)")


if __name__ == "__main__":
    main()
