"""Physics refinement of VMP22 'all' with realistic residual scales (operator, 2026-11-28).

Start: VMP22 'all' best.pt (VMP22 hard decoder unchanged: contacts and Robin by construction, T from G - R over the
500 nodes, jn + jp = T jgen). Float32 network, decoder and physics in float64.
Each step (64 random train MPP-window states, reshuffled every epoch):
  data      pass over the 500 nodes / 499 faces: sum over phi, phi_n, phi_p, Jn, Jp of mean((e / s_c)^2), where s_c is
            the train RMSE of VMP22 'all' itself on that channel (fixed at start), weight DATA_WEIGHT;
  physics   at the 200 points of pilot23.draw (5 + 5 contact indices, 190 with c = 0.5), continuous (autograd):
              Poisson    (-eps phi'' - (p - n + N)) / max(n, p, |N|) / TAU_P
              continuity (J' +- (G - R)) / Gmax / TAU_C
              transport  (J / (mu n) - phi_q') * dx / TAU_T            (quasi-Fermi step per cell)
            scales computed from the prediction and detached; plain mean of squares; junction nodes jl-1..jl+2 and
            faces jl-2..jl+2 and the contact node excluded. Robin is exact by construction and not used or reported.
Adam at the lr VMP22 ended with (2e-6 = 2 % of 1e-4; 1e-4 destroyed the model in the first launch), one
warm-up epoch then constant, clip 1, fixed weights, 50 epochs.
Validation every epoch on the val MPP window (all nodes): MSE of the five outputs, realistic residuals (median, p95,
RMSE) in continuous form, and PCE / Vmp MAE from the full predicted J-V curves. Writes history.json, last.pt,
best_pce.pt, best_phys.pt into --out (must not exist).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verificar_200 as V2  # noqa: E402

RQ, IR = V2.RQ, V2.IR
P, E, pilot, v10, v13, v20, dd, v3, v6 = V2.P, V2.E, V2.pilot, V2.v10, V2.v13, V2.v20, V2.dd, V2.v3, V2.v6
from cpts import data_m  # noqa: E402

N, BATCH, DATA_WEIGHT, VAL_CHUNK = 500, 64, 10.0, 24
TAU_P, TAU_C, TAU_T_MV = 1e-2, 1e-2, 0.03
VTH_MV = 1000 * v3.VTH
TAU_T = TAU_T_MV / VTH_MV
PHYS = ("poisson", "continuidad_n", "continuidad_p", "transporte_n", "transporte_p")
CHANNELS = ("phi", "phi_n", "phi_p", "Jn", "Jp")


def fields_and_refs(model, data, st, d, k):
    B = data.B
    ctx = pilot.context(model, data, st, d, k)
    _, (jn, jp) = pilot.evaluate_at(model, data, st, d, data.sf[d].double(), ctx)
    jg = data.jgen[d].double()[:, None]
    pot = B.POT[d, k].double()
    pred = (ctx.pot[0], ctx.pot[1], ctx.pot[2], jn / jg, jp / jg)
    ref = (pot[..., 0], pot[..., 1], pot[..., 2], B.JN[d, k].double() / jg, B.JP[d, k].double() / jg)
    return ctx, pred, ref


def physics_terms(model, data, st, d, k, idx, ctx):
    B = data.B
    m, XD, _ = v6.cell(data, d)
    for a in ("eps", "mn", "mp"):
        if getattr(m, a).shape[-1] != 1:
            raise ValueError(f"material attribute {a} is not per device")
    L = data.length[d].double()
    L = L[:, None] if L.dim() == 1 else L
    s_n = B.S[d].double().gather(1, idx).clone().requires_grad_()
    s_f = data.sf[d].double().gather(1, idx).clone().requires_grad_()
    pot, (jn, jp) = pilot.evaluate_at(model, data, st, d, s_n, ctx)
    potf, (jnf, jpf) = pilot.evaluate_at(model, data, st, d, s_f, ctx)
    g = lambda y, s: torch.autograd.grad(y.sum(), s, create_graph=True, retain_graph=True)[0] / L
    ddphi = g(g(pot[0], s_n), s_n); djn = g(jn, s_n); djp = g(jp, s_n)
    dn_f, dp_f = g(potf[1], s_f), g(potf[2], s_f)
    n, p = dd.n_density(m, pot[0], pot[1]), dd.p_density(m, pot[0], pot[2])
    R = dd.recombination(m, n, p)
    G, nd = B.G[d].double().gather(1, idx), B.ND[d].double().gather(1, idx)
    qs = torch.maximum(torch.maximum(n, p), nd.abs()).detach()
    gmax = B.GMAX[d].double()[:, None]
    nf, pf = dd.n_density(m, potf[0], potf[1]), dd.p_density(m, potf[0], potf[2])
    h = XD.double().diff(dim=1).gather(1, idx)
    jl, _ = E.junction_nodes(data, d)
    jl_ = jl[:, None]
    node_ok = (idx >= 1) & ((idx < jl_ - 1) | (idx > jl_ + 2))
    face_ok = (idx < jl_ - 2) | (idx > jl_ + 2)
    r = {"poisson": ((-m.eps * ddphi - (p - n + nd)) / qs / TAU_P, node_ok),
         "continuidad_n": ((djn + G - R) / gmax / TAU_C, node_ok),
         "continuidad_p": ((djp - G + R) / gmax / TAU_C, node_ok),
         "transporte_n": ((jnf - m.mn * nf * dn_f) * h / (m.mn * nf.detach()) / TAU_T, face_ok),
         "transporte_p": ((jpf - m.mp * pf * dp_f) * h / (m.mp * pf.detach()) / TAU_T, face_ok)}
    return {key: (v.square() * msk).sum() / msk.sum() for key, (v, msk) in r.items()}


@torch.no_grad()
def data_scales(model, train, st, gen):
    rows = torch.randperm(len(train.d), generator=gen)[:1024].to(train.d.device)
    sq = dict.fromkeys(CHANNELS, 0.); cnt = dict.fromkeys(CHANNELS, 0)
    for r_ in rows.split(VAL_CHUNK):
        _, pred, ref = fields_and_refs(model, train, st, train.d[r_], train.k[r_])
        for c, a, b in zip(CHANNELS, pred, ref):
            sq[c] += float((a - b).square().sum()); cnt[c] += (a - b).numel()
    return {c: (sq[c] / cnt[c]) ** .5 for c in CHANNELS}


def validate(model, val, st):
    B = val.B
    sq = dict.fromkeys(CHANNELS, 0.); cnt = dict.fromkeys(CHANNELS, 0)
    phys = {}
    for r_ in torch.arange(len(val.d), device=val.d.device).split(VAL_CHUNK):
        d, k = val.d[r_], val.k[r_]
        with torch.no_grad():
            _, pred, ref = fields_and_refs(model, val, st, d, k)
            jg = val.jgen[d].double()[:, None]
            for c, a, b in zip(CHANNELS, pred, ref):
                e = (a - b) * (jg * v3.J0 * 1000 if c.startswith("J") else 1)
                sq[c] += float(e.square().sum()); cnt[c] += e.numel()
        for key, (rr, msk) in V2.continuous_scaled(model, val, st, d, k).items():
            phys.setdefault(key, []).append(rr[msk].abs().cpu().numpy())
    mse = {c: sq[c] / cnt[c] for c in CHANNELS}
    res = {key: {"median": float(np.median(np.concatenate(v))), "p95": float(np.quantile(np.concatenate(v), .95)),
                 "rmse": float(np.sqrt(np.mean(np.concatenate(v) ** 2)))} for key, v in phys.items()}
    return mse, res, pce_validation(model, val, st)


@torch.no_grad()
def pce_validation(model, val, st):
    B = val.B
    d_all, k_all = B.VM.nonzero(as_tuple=True)
    pred = np.full(tuple(B.VM.shape), np.nan); ref = np.full_like(pred, np.nan)
    for d, k in zip(d_all.split(96), k_all.split(96)):
        ctx = pilot.context(model, val, st, d, k)
        jt = (ctx.T[:, 0] * val.jgen[d] * v3.J0).cpu().numpy()
        pred[d.cpu().numpy(), k.cpu().numpy()] = jt
        ref[d.cpu().numpy(), k.cpu().numpy()] = ((B.JN[d, k] + B.JP[d, k]).double().mean(1) * v3.J0).cpu().numpy()
    err, verr = [], []
    for i, count in enumerate(val.count):
        v = val.volts[i, :count]
        a = v3.pce.jv_summary(v, pred[i, :count], val.p_in[i]); t = v3.pce.jv_summary(v, ref[i, :count], val.p_in[i])
        err.append(100 * abs(a["pce"] - t["pce"])); verr.append(1000 * abs(a["vmax"] - t["vmax"]))
    err, verr = np.asarray(err), np.asarray(verr)
    return {"PCE_MAE_pp": float(err.mean()), "PCE_p95_pp": float(np.quantile(err, .95)),
            "Vmp_MAE_mV": float(np.nanmean(verr))}


def show(tag, mse, res, pce):
    print(f"[{tag}] PCE MAE {pce['PCE_MAE_pp']:.4f} pp (p95 {pce['PCE_p95_pp']:.4f}) | Vmp MAE {pce['Vmp_MAE_mV']:.2f} mV",
          flush=True)
    print(f"[{tag}] MSE phi={mse['phi']:.3e} phi_n={mse['phi_n']:.3e} phi_p={mse['phi_p']:.3e} kT^2 | "
          f"Jn={mse['Jn']:.3e} Jp={mse['Jp']:.3e} (mA/cm2)^2", flush=True)
    print(f"[{tag}] fisica " + " | ".join(
        f"{k}: med {v['median']:.2e} p95 {v['p95']:.2e} rmse {v['rmse']:.2e}" for k, v in res.items()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--init", default=None, help="checkpoint to start from (default: VMP22 'all' best.pt)")
    ap.add_argument("--scales-from", default=None, help="history.json whose data scales are reused")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    dev = "cuda"
    torch.manual_seed(args.seed)
    root = v10.fixed_root()
    refs, rows = pilot.split_refs(root, "train")
    specs = data_m.xi_specs(rows)
    train = pilot.load_data(refs, specs, dev)
    st = v10.Stats8(train, torch.arange(train.B.D, device=dev))
    W = P.load_window(train, refs, "train", root)
    val = pilot.load_data(pilot.split_refs(root, "val")[0], specs, dev)
    model = v20.JointPair(v13.Net13(train.x.shape[1])).to(dev)
    init = args.init or RQ.PATH
    model.load_state_dict(torch.load(init, map_location="cpu", weights_only=False)["model"], strict=True)
    gen_cpu = torch.Generator().manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    model.eval()
    if args.scales_from:
        scales = json.loads(Path(args.scales_from).read_text())["config"]["data_scales"]
        torch.randperm(len(train.d), generator=gen_cpu)
        print("data scales reused from " + args.scales_from + ": " + json.dumps(scales), flush=True)
    else:
        scales = data_scales(model, train, st, gen_cpu)
        print("data scales (train RMSE of the start model): " + json.dumps(scales), flush=True)
    model.train(); model.zero_grad(set_to_none=True)
    ctx, pred, ref = fields_and_refs(model, train, st, train.d[:4], train.k[:4])
    sum(((a - b) / scales[c]).square().mean() for c, a, b in zip(CHANNELS, pred, ref)).backward()
    params = [p for p in model.parameters() if p.grad is not None]
    for p in model.parameters():
        p.requires_grad_(p.grad is not None)
    print(f"trained params {sum(p.numel() for p in params)}; train states {len(train.d)}; batch {BATCH}; "
          f"tau P={TAU_P} C={TAU_C} T={TAU_T_MV} mV; data weight {DATA_WEIGHT}", flush=True)
    steps_epoch = math.ceil(len(train.d) / BATCH); steps = steps_epoch * args.epochs
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1., (i + 1) / steps_epoch))
    history = {"config": {"source": init, "scales_from": args.scales_from, "batch": BATCH, "lr": args.lr, "schedule": "one warm-up epoch, then constant", "epochs": args.epochs, "data_weight": DATA_WEIGHT,
                          "tau": {"poisson": TAU_P, "continuity": TAU_C, "transport_mV": TAU_T_MV},
                          "data_scales": scales, "samples": P.SAMPLES, "centre": P.CENTRE, "loss": "plain mean of squares"},
               "epochs": []}
    model.eval()
    mse, res, pce = validate(model, val, st)
    model.train()
    show("epoch 0", mse, res, pce)
    history["epochs"].append({"epoch": 0, "val_mse": mse, "val_phys": res, "val_pce": pce})
    best_pce = pce["PCE_MAE_pp"]
    best_phys = res["poisson"]["p95"] + res["continuidad_n"]["p95"]
    step = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = torch.randperm(len(train.d), generator=gen_cpu).to(dev)
        acc = {}
        for rows_ in order.split(BATCH):
            step += 1
            d, k = train.d[rows_], train.k[rows_]
            idx = P.draw(W, rows_, gen)
            ctx, pred, ref = fields_and_refs(model, train, st, d, k)
            terms = {c: ((a - b) / scales[c]).square().mean() for c, a, b in zip(CHANNELS, pred, ref)}
            terms.update(physics_terms(model, train, st, d, k, idx, ctx))
            loss = DATA_WEIGHT * sum(terms[c] for c in CHANNELS) + sum(terms[k_] for k_ in PHYS)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            for key, v in terms.items():
                acc[key] = acc.get(key, 0.) + float(v.detach())
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{steps}: " + " ".join(f"{k_}={float(v):.3g}" for k_, v in terms.items()),
                      flush=True)
        train_terms = {key: v / steps_epoch for key, v in acc.items()}
        model.eval()
        mse, res, pce = validate(model, val, st)
        model.train()
        print(f"epoch {epoch}/{args.epochs} ({time.time() - t0:.0f}s) train " +
              " ".join(f"{k_}={v:.3g}" for k_, v in train_terms.items()), flush=True)
        show(f"epoch {epoch}", mse, res, pce)
        history["epochs"].append({"epoch": epoch, "train_terms": train_terms, "val_mse": mse, "val_phys": res,
                                  "val_pce": pce, "lr": sched.get_last_lr()[0]})
        ck = {"model": model.state_dict(), "epoch": epoch, "step": step, "stats": st.as_dict()}
        torch.save(ck, out / "last.pt")
        if pce["PCE_MAE_pp"] < best_pce:
            best_pce = pce["PCE_MAE_pp"]; torch.save(ck, out / "best_pce.pt")
        ph = res["poisson"]["p95"] + res["continuidad_n"]["p95"]
        if ph < best_phys:
            best_phys = ph; torch.save(ck, out / "best_phys.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    (out / "DONE").write_text("ok\n")
    print("REFINA_FISICA DONE", flush=True)


if __name__ == "__main__":
    main()
