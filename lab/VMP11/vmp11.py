"""VMP11: VMP10 trained for 1000 epochs, data arm vs physics arm with trial_24 multipliers, raw-residual evaluation.

Training is VMP10 unchanged (model, normalisation, loss, gradient-norm lambdas every cal_every steps with EMA 0.1,
physics warm-in, checkpoint score). The network sees only rescaled quantities. Evaluation adds:
  * raw residuals: phys_residuals' scalings undone, i.e. deltapv's own dimensionless rows (guide rule 7)
      cont_raw = cont * gmax                     (-R + G + dJ/dx at the interior nodes)
      pois_raw = pois * max(n, p, |N_D|)         (Poisson row)
      sg_raw   = sg * mu Q exp(+-phi_q) / dx     (= SG(phi, phi_q) - J_pred on the faces)
    measured at step 0 (initial net), at every evaluation, and on the stored dPV states (floor of the data);
  * operator metrics 1-3 (no Voc, no V = 0): V_mp of the predicted curve (argmax of the spline power on the window
    placed by the V_mp head), J_mp = P_max / V_mp, and the J(V) error on the stored window.
Test is never read."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VMP10"))
import vmp10 as v10  # noqa: E402

v6, v5, v3, dd = v10.v6, v10.v5, v10.v3, v10.dd
pce = v3.pce
K = v10.K
DATA, PHYS = v10.DATA, v10.PHYS
LAM_MIN, LAM_MAX = v10.LAM_MIN, v10.LAM_MAX
TO_MA_CM2 = 1e3 * v3.J0          # dimensionless deltapv current -> mA/cm^2


def raw_residuals(r, phi, phin, phip, sa):
    """Undo the scalings of v3.phys_residuals: deltapv's dimensionless rows, same states and predicted currents."""
    m, XD, ND, gmax = sa["m"], sa["XD"], sa["ND"], sa["gmax"]
    dx = XD[:, 1:] - XD[:, :-1]
    n, p = dd.n_density(m, phi, phin), dd.p_density(m, phi, phip)
    qs = torch.maximum(torch.maximum(n, p), ND.abs())[:, 1:-1]
    psi_n = m.Chi + torch.log(m.Nc) + phi
    psi_p = m.Chi + m.Eg - torch.log(m.Nv) + phi
    fn = m.mn * dd._bernoulli_q(psi_n[:, :-1], psi_n[:, 1:], +1) * torch.exp(phin[:, :-1]) / dx
    fp = m.mp * dd._bernoulli_q(psi_p[:, :-1], psi_p[:, 1:], -1) * torch.exp(-phip[:, :-1]) / dx
    nf = dx.shape[1]
    return {"cont": r["cont"] * gmax[:, None], "pois": r["pois"] * qs,
            "sg": torch.cat([r["sg"][:, :nf] * fn, r["sg"][:, nf:] * fp], -1)}


def summary(chunks):
    x = torch.cat(chunks).double().numpy()
    return {"median": float(np.median(x)), "mean": float(x.mean()), "p95": float(np.percentile(x, 95))}


@torch.no_grad()
def stored_floor(data, chunk=40):
    """Raw and scaled residuals of the stored dPV states themselves (stored potentials and stored currents)."""
    B, D = data.B, data.B.D
    res, raw = {t: [] for t in PHYS}, {t: [] for t in PHYS}
    for a in range(0, D, chunk):
        ids = torch.arange(a, min(a + chunk, D), device=data.x.device)
        d = ids[:, None].expand(-1, K).reshape(-1)
        k = data.idx[ids].reshape(-1)
        pot = [B.POT[d, k, :, c] for c in range(3)]
        sa = v3.state_args(data, d, k)
        r = v3.phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=B.JN[d, k], Jp=B.JP[d, k], **sa)
        rr = raw_residuals(r, pot[0], pot[1], pot[2], sa)
        for t in PHYS:
            res[t].append(r[t].abs().reshape(-1).cpu())
            raw[t].append(rr[t].abs().reshape(-1).cpu())
    return {"scaled": {t: summary(x) for t, x in res.items()}, "raw": {t: summary(x) for t, x in raw.items()}}


@torch.no_grad()
def evaluate11(model, data, st, chunk=40):
    ev = v6.evaluate6(model, data, st, chunk)               # PCE on the predicted and stored windows (unchanged)
    B, D = data.B, data.B.D
    trel, jerr, jrel = [], [], []
    res, raw = {t: [] for t in (*PHYS, "bc")}, {t: [] for t in PHYS}
    for a in range(0, D, chunk):
        ids = torch.arange(a, min(a + chunk, D), device=data.x.device)
        d = ids[:, None].expand(-1, K).reshape(-1)
        k = data.idx[ids].reshape(-1)
        pot, Jn, Jp, T, _, _ = v10.state8(model, data, d, B.V[d, k], st)
        t_st = (B.JN[d, k] + B.JP[d, k]).mean(-1) / data.jgen[d]
        trel.append(((T - t_st).abs() / t_st.abs()).cpu())
        jerr.append(((T - t_st) * data.jgen[d]).abs().cpu() * TO_MA_CM2)
        jrel.append((100 * (T - t_st).abs() / t_st.abs()).cpu())
        sa = v3.state_args(data, d, k)
        r = v3.phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=Jn, Jp=Jp, **sa)
        rr = raw_residuals(r, pot[0], pot[1], pot[2], sa)
        for t in res:
            res[t].append(r[t].abs().reshape(-1).cpu())
        for t in raw:
            raw[t].append(rr[t].abs().reshape(-1).cpu())
    trel = torch.cat(trel).numpy()
    ev["T_rel_err"] = {"median": float(np.median(trel)), "p95": float(np.percentile(trel, 95))}
    ev["residual_median"] = {t: float(torch.cat(x).median()) for t, x in res.items()}
    ev["raw_residual"] = {t: summary(x) for t, x in raw.items()}
    je, jr = torch.cat(jerr).double().numpy(), torch.cat(jrel).double().numpy()
    ev["jv_window"] = {"mae_mAcm2": float(je.mean()), "p95_mAcm2": float(np.percentile(je, 95)),
                       "max_mAcm2": float(je.max()), "rel_mean_pct": float(jr.mean()),
                       "rel_p95_pct": float(np.percentile(jr, 95))}
    # Metrics 1-2 on the window the V_mp head places (the same window that gives the predicted PCE).
    vmp_hat = model.voc(data.x).squeeze(-1).double().cpu().numpy() * st.vmp_std + st.vmp_mean
    lo = np.maximum(1, np.rint(vmp_hat / v5.STEP_V) - 6)
    volts = (lo[:, None] + np.arange(K)) * v5.STEP_V
    Ts = []
    for a in range(0, D, chunk):
        ids = torch.arange(a, min(a + chunk, D), device=data.x.device)
        d = ids[:, None].expand(-1, K).reshape(-1)
        v = torch.as_tensor(volts[a:a + len(ids)].reshape(-1) / v3.VTH, dtype=torch.float64, device=d.device)
        Ts.append(v6.state6(model, data, d, v, st)[3])
    J = (v3.J0 * data.jgen[:, None] * torch.cat(Ts).reshape(D, K)).cpu().numpy()            # A/cm^2
    pv = np.array([pce.calc_pmax(v, j * 1e4) for v, j in zip(volts, J)])                     # W/m^2, V
    vmp_curve, jmp = pv[:, 1], 0.1 * pv[:, 0] / pv[:, 1]                                       # V, mA/cm^2
    jmp_ref = 0.1 * data.pmax_true / data.vmp
    ev["vmp_curve"] = {"mae_mV": float(1e3 * np.abs(vmp_curve - data.vmp).mean()),
                       "bias_mV": float(1e3 * (vmp_curve - data.vmp).mean()),
                       "max_mV": float(1e3 * np.abs(vmp_curve - data.vmp).max())}
    e = jmp - jmp_ref
    ev["jmp"] = {"mae_mAcm2": float(np.abs(e).mean()), "bias_mAcm2": float(e.mean()),
                 "max_mAcm2": float(np.abs(e).max()), "rel_mean_pct": float(100 * np.abs(e / jmp_ref).mean()),
                 "rel_max_pct": float(100 * np.abs(e / jmp_ref).max())}
    return ev


def metrics_line(ev, start):
    raw = ev["raw_residual"]
    rr = " ".join(f"{t} {raw[t]['median']:.2e} (x{raw[t]['median'] / start[t]:.2g})" for t in PHYS)
    return (f"raw res med {rr} | Vmp curve {ev['vmp_curve']['mae_mV']:.2f} mV | Jmp {ev['jmp']['mae_mAcm2']:.4f} "
            f"mA/cm2 ({ev['jmp']['rel_mean_pct']:.3f}%) | J win MAE {ev['jv_window']['mae_mAcm2']:.4f} mA/cm2 "
            f"({ev['jv_window']['rel_mean_pct']:.3f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("data", "phys"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=v10.fixed_root())
    for name in PHYS:
        ap.add_argument(f"--m-{name}", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=1000)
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

    devs, specs = v3.load_split(args.data, "train")
    tr = v5.Data5(devs, dev)
    del devs
    va = v5.Data5(v3.load_split(args.data, "val", specs)[0], dev)
    st = v10.Stats8(tr, torch.arange(tr.B.D, device=dev))
    steps = args.steps or math.ceil(args.epochs * tr.B.D / args.batch)
    warm = min(500, steps // 10)
    eligible_from = round(args.eligible * steps)
    log(json.dumps({**{k_: str(x) for k_, x in vars(args).items()}, "steps": steps, "warm": warm,
                    "eligible_from": eligible_from, "n_train": tr.B.D, "n_val": va.B.D}))
    torch.manual_seed(args.seed)
    model = v6.VMP6Net(tr.x.shape[1]).to(dev)
    params = list(model.parameters())
    voc_params = list(model.voc_net.parameters())
    voc_param_ids = {id(p) for p in voc_params}
    profile_params = [p for p in params if id(p) not in voc_param_ids]
    checks = v10.self_test(model, tr, va, st, args, log)
    floor = stored_floor(va)
    log("[floor] stored dPV val states, raw residual median "
        + " ".join(f"{t} {floor['raw'][t]['median']:.2e}" for t in PHYS))
    model.eval()
    ev0 = evaluate11(model, va, st)
    model.train()
    start = {t: ev0["raw_residual"][t]["median"] for t in PHYS}
    log(f"[{args.arm}] 0/{steps} START | PCE MAE {ev0['pred']['mae_pp']:.4f} pp | " + metrics_line(ev0, start))
    hist = [{"step": 0, "val": ev0}]
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * (
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps))))
    with_phys = args.arm != "data"
    active = DATA + (PHYS if with_phys else ())
    lam = {}
    calibrations, clip_norms = [], []
    best, best_step, bad, t0 = math.inf, 0, 0, time.time()
    order = torch.empty(0, dtype=torch.long, device=dev)
    done = 0
    for step in range(steps):
        while order.numel() < args.batch:
            order = torch.cat((order, torch.randperm(tr.B.D, generator=gen, device=dev)))
        ids, order = order[:args.batch], order[args.batch:]
        terms, bc, _ = v10.terms8(model, tr, st, ids, args.phys_dev, with_phys)
        if not all(bool(torch.isfinite(t_)) for t_ in terms.values()):
            raise FloatingPointError(f"nonfinite term at step {step + 1}: {({n: float(t_) for n, t_ in terms.items()})}")
        w = {n: (min(1.0, 0.05 + 0.95 * step / warm) if n in PHYS else 1.0) for n in active}
        if step % args.cal_every == 0:
            g = v10.flat_grads(terms, params)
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
            ev = evaluate11(model, va, st)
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
                    for name, group in zip(("vmp_net", "profile"), norms.T)}
            hist.append({"step": done, "val": ev, "lam": dict(lam), "w": w, "m": m,
                         "terms": {n: float(t_) for n, t_ in terms.items()}, "bc_batch": bc,
                         "clip": clip, "calibrations": calibrations})
            calibrations, clip_norms = [], []
            (args.out / "history.json").write_text(json.dumps(
                {"self_test": checks, "stored_floor": floor, "start_raw_median": start, "hist": hist}, indent=1))
            clip_line = " ".join(f"{n}={x['mean_norm']:.2g}/{x['clipped_fraction']:.0%}" for n, x in clip.items())
            log(f"[{args.arm}] {done}/{steps} | PCE MAE {p['mae_pp']:.4f} pp (bias {p['bias_pp']:+.4f}, max {p['max_pp']:.3f})"
                f" | rel err mean {p['rel_mean_pct']:.3f}% p95 {p['rel_p95_pct']:.2f}% max {p['rel_max_pct']:.2f}%"
                f" | <=1%: {100 * p['within_1pct']:.1f}% | T_phys rel err med {ev['T_rel_err']['median']:.2e}"
                f" | Vmp head {ev['vmp_mae_mV']:.2f} mV | " + metrics_line(ev, start)
                + f" | scaled res med pois {rm['pois']:.2e} sg {rm['sg']:.2e} cont {rm['cont']:.2e} bc {rm['bc']:.1e}"
                + " | lam " + " ".join(f"{n}={lam[n]:.2g}" for n in active)
                + f" | clip {clip_line} ({time.time() - t0:.0f}s)" + (" *best" if imp else ""))
            if bad >= args.patience:
                log(f"[{args.arm}] early stop at {done}: no improvement for {bad} evals")
                break
    (args.out / "history.json").write_text(json.dumps(
        {"self_test": checks, "stored_floor": floor, "start_raw_median": start, "hist": hist}, indent=1))
    torch.save({"model": model.state_dict(), "step": done, "stats": st.as_dict(), "lam": lam}, args.out / "last.pt")
    if best_step:
        ck = torch.load(args.out / "best.pt", map_location=dev)
        bv = ck["val"]
        best_raw = {t: bv["raw_residual"][t]["median"] for t in PHYS}
        final = {"best_step": ck["step"], "m": m, "arm": args.arm, "window": bv, "stored_floor": floor,
                 "start": {"raw_median": start, "val": ev0},
                 "raw_reduction_factor": {t: start[t] / best_raw[t] for t in PHYS}}
        (args.out / "final.json").write_text(json.dumps(final, indent=1))
        pv = bv["pred"]
        log(f"[{args.arm}] VMP11 DONE best step {best_step} | PCE MAE {pv['mae_pp']:.4f} pp | rel err mean "
            f"{pv['rel_mean_pct']:.3f}% max {pv['rel_max_pct']:.2f}% | " + metrics_line(bv, start)
            + " | raw residual start -> best " + " ".join(f"{t} {start[t]:.2e}->{best_raw[t]:.2e}" for t in PHYS))
    else:
        log(f"[{args.arm}] VMP11 DONE (no eligible checkpoint)")


if __name__ == "__main__":
    main()
