"""E13: adaptive learning-rate rule, arms all (E12 loss) and control, trained from scratch (experiments v24, [exp:E13]).

Copy of e12_una_continuidad.py (same bytes for data, model, seed, batches, physics points and validation) with two
changes:
  arms      --arm all uses the E12 loss (Staged_PINN_Solar.e12); --arm control trains on data only and logs the five
            physics terms detached, as the E11 control did;
  lr        the warm-up + cosine LambdaLR is replaced by Staged_PINN_Solar.e13.AdaptiveLR, fed after every epoch with
            the arm's own mean training loss (train_terms["total"]); validation never decides the lr. The lr of every
            step, each decision and the rule state are written to history.json and to every checkpoint.
Comparators: E12 all and E11 control, not retrained.

The E12 description below still holds for everything else.

E12: E11 physics arm with a single continuity term, trained from scratch (experiments v22, [exp:E12]).

Copy of e11_desde_cero.py (same bytes for data, model, seed, batches, physics points, lr and validation); the only
change is the loss: Staged_PINN_Solar.e12 keeps poisson, continuidad_n, transporte_n and transporte_p in the gradient
and logs continuidad_p detached (the VMP22 decoder makes it the electron term with the opposite sign). Every epoch
records continuity_identity = |C_n - C_p| / C_n. Comparators: E11 all and control, not retrained.

The E11 description below still holds for everything else.

E11: VMP26 formulation trained from scratch, physics arm vs data-only control (operator, 2026-11-29).

No checkpoint is loaded: the VMP22 architecture (JointPair(Net13) with the VMP22 hard decoder) starts from its
default random initialisation under --seed, identical in both arms. Everything else is refina_fisica.py (VMP26):
  data      sum over phi, phi_n, phi_p, Jn, Jp of mean((e / s_c)^2), s_c the fixed VMP26 data scales (constants read
            from --scales-from), weight DATA_WEIGHT = 10;
  physics   refina_fisica.physics_terms: realistic scales tau_P = 1 %, tau_C = 1 %, tau_T = 0.03 mV, plain mean of
            squares, weight 1 (fixed);
  arm all     loss = data + physics;
  arm control loss = data; the physics terms are computed on the same batches and logged only (detached).
Adam, clip 1, batch 64 MPP-window states; lr: one warm-up epoch, then cosine from --lr to 2 % of it at the last step.
Validation every epoch on the 195 val devices of base_fixed (operator: the 179-device panel was dropped to cut
epoch time): MSE of the five outputs,
realistic residuals (median, p95, RMSE), PCE MAE / p95, relative PCE error and Vmp MAE from the full predicted J-V
curves, equal weight per device. Writes history.json, last.pt, best_pce.pt,
best_phys.pt (val 195) and ep{100,200,...}.pt into --out (must not exist).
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
import refina_fisica as RF  # noqa: E402

V2, P, pilot, v10, v13, v20, v3 = RF.V2, RF.P, RF.pilot, RF.v10, RF.v13, RF.v20, RF.v3
from cpts import data_m  # noqa: E402
from Staged_PINN_Solar import e12 as E12  # noqa: E402
from Staged_PINN_Solar import e13 as E13  # noqa: E402

CHANNELS, PHYS, BATCH, DATA_WEIGHT, VAL_CHUNK = RF.CHANNELS, RF.PHYS, RF.BATCH, RF.DATA_WEIGHT, RF.VAL_CHUNK
SNAPSHOT_EVERY = 100


def as_pilot_data(devs, device):
    """Same post-processing as pilot.load_data, from already loaded (ref, device, cell) tuples."""
    data = v13.Data13(devs, device)
    d = torch.arange(data.B.D, device=device)
    data.d = d[:, None].expand_as(data.idx).flatten()
    data.k = data.idx.flatten()
    data.length = data.B.XD[:, -1:] - data.B.XD[:, :1]
    data.vmp_tensor = torch.as_tensor(data.vmp, device=device)
    data.reference = pilot.targets(data)
    return data


def validate_raw(model, data, st):
    """Raw per-cohort sums so that cohorts can be pooled exactly."""
    sq = dict.fromkeys(CHANNELS, 0.); cnt = dict.fromkeys(CHANNELS, 0); phys = {}
    for r_ in torch.arange(len(data.d), device=data.d.device).split(VAL_CHUNK):
        d, k = data.d[r_], data.k[r_]
        with torch.no_grad():
            _, pred, ref = RF.fields_and_refs(model, data, st, d, k)
            jg = data.jgen[d].double()[:, None]
            for c, a, b in zip(CHANNELS, pred, ref):
                e = (a - b) * (jg * v3.J0 * 1000 if c.startswith("J") else 1)
                sq[c] += float(e.square().sum()); cnt[c] += e.numel()
        for key, (rr, msk) in V2.continuous_scaled(model, data, st, d, k).items():
            if "robin" not in key:
                phys.setdefault(key, []).append(rr[msk].abs().cpu().numpy())
    B = data.B
    d_all, k_all = B.VM.nonzero(as_tuple=True)
    pred = np.full(tuple(B.VM.shape), np.nan); ref = np.full_like(pred, np.nan)
    with torch.no_grad():
        for d, k in zip(d_all.split(96), k_all.split(96)):
            ctx = pilot.context(model, data, st, d, k)
            pred[d.cpu().numpy(), k.cpu().numpy()] = (ctx.T[:, 0] * data.jgen[d] * v3.J0).cpu().numpy()
            ref[d.cpu().numpy(), k.cpu().numpy()] = (
                (B.JN[d, k] + B.JP[d, k]).double().mean(1) * v3.J0).cpu().numpy()
    pce_pp, pce_rel, vmp_mv = [], [], []
    for i, count in enumerate(data.count):
        v = data.volts[i, :count]
        a = v3.pce.jv_summary(v, pred[i, :count], data.p_in[i]); t = v3.pce.jv_summary(v, ref[i, :count], data.p_in[i])
        pce_pp.append(100 * abs(a["pce"] - t["pce"])); pce_rel.append(100 * abs(a["pce"] - t["pce"]) / abs(t["pce"]))
        vmp_mv.append(1000 * abs(a["vmax"] - t["vmax"]))
    return {"sq": sq, "cnt": cnt, "phys": {k_: np.concatenate(v) for k_, v in phys.items()},
            "pce_pp": np.asarray(pce_pp), "pce_rel": np.asarray(pce_rel), "vmp_mv": np.asarray(vmp_mv)}


def summarise(raws):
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


def validate(model, cohorts, st):
    model.eval()
    raws = [validate_raw(model, data, st) for data in cohorts]
    model.train()
    return {"val195": summarise(raws)}


def show(tag, val):
    for name, s in val.items():
        p, m = s["pce"], s["mse"]
        print(f"[{tag} {name}] PCE MAE {p['PCE_MAE_pp']:.4f} pp (p95 {p['PCE_p95_pp']:.4f}) | rel mean "
              f"{p['PCE_rel_mean_pct']:.3f} % p95 {p['PCE_rel_p95_pct']:.3f} % max {p['PCE_rel_max_pct']:.2f} % | "
              f"within 1 % {p['within_1pct']}/{p['devices']} | Vmp MAE {p['Vmp_MAE_mV']:.2f} mV", flush=True)
        print(f"[{tag} {name}] MSE phi={m['phi']:.3e} phi_n={m['phi_n']:.3e} phi_p={m['phi_p']:.3e} kT^2 | "
              f"Jn={m['Jn']:.3e} Jp={m['Jp']:.3e} (mA/cm2)^2", flush=True)
        print(f"[{tag} {name}] fisica " + " | ".join(
            f"{k}: med {v['median']:.2e} p95 {v['p95']:.2e} rmse {v['rmse']:.2e}" for k, v in s["phys"].items()),
            flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("all", "control"), required=True)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scales-from", required=True, help="history.json whose fixed data scales are reused")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    dev = "cuda"
    root = v10.fixed_root()
    refs, rows = pilot.split_refs(root, "train")
    specs = data_m.xi_specs(rows)
    train = pilot.load_data(refs, specs, dev)
    st = v10.Stats8(train, torch.arange(train.B.D, device=dev))
    W = P.load_window(train, refs, "train", root)
    val = pilot.load_data(pilot.split_refs(root, "val")[0], specs, dev)
    if set(train.B.uids) & set(val.B.uids):
        raise ValueError("train and val overlap")
    cohorts = (val,)  # operator 2026-11-29: validate on the 195 val devices only, to cut epoch time
    print(f"train {train.B.D} devices / {len(train.d)} states; validation {val.B.D} devices", flush=True)

    torch.manual_seed(args.seed)
    model = v20.JointPair(v13.Net13(train.x.shape[1])).to(dev)
    print(f"random initialisation (seed {args.seed}); no checkpoint loaded", flush=True)
    gen_cpu = torch.Generator().manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    scales = json.loads(Path(args.scales_from).read_text())["config"]["data_scales"]
    print("fixed data scales from " + args.scales_from + ": " + json.dumps(scales), flush=True)

    model.train(); model.zero_grad(set_to_none=True)
    _, pred, ref = RF.fields_and_refs(model, train, st, train.d[:4], train.k[:4])
    sum(((a - b) / scales[c]).square().mean() for c, a, b in zip(CHANNELS, pred, ref)).backward()
    params = [p for p in model.parameters() if p.grad is not None]
    for p in model.parameters():
        p.requires_grad_(p.grad is not None)
    model.zero_grad(set_to_none=True)
    steps_epoch = math.ceil(len(train.d) / BATCH)
    rule = E13.AdaptiveLR(steps_epoch)
    opt = torch.optim.Adam(params, lr=rule.lr_for(0))

    def set_lr(i):
        lr_ = rule.lr_for(i)
        for g in opt.param_groups:
            g["lr"] = lr_
    cfg = rule.cfg
    print(f"arm {args.arm}; trained params {sum(p.numel() for p in params)}; batch {BATCH}; {steps_epoch} steps/epoch; "
          f"lr rule E13: warm-up {cfg.start:.0e} -> {cfg.peak:.0e} over {cfg.warmup_epochs} epochs, then x{cfg.factor} "
          f"when the {cfg.window}-epoch slope of ln L is not significantly negative (t {cfg.t_crit:.4f}) or L > "
          f"{cfg.explosion:g} x min, floor {cfg.floor:.0e}; tau P={RF.TAU_P} C={RF.TAU_C} T={RF.TAU_T_MV} mV; "
          f"data weight {DATA_WEIGHT}, physics weight {1 if args.arm == 'all' else 0}", flush=True)
    physics_with_gradient = list(E12.GRADIENT_TERMS) if args.arm == "all" else []
    history = {"config": {"experiment": "E13", "physics_terms_with_gradient": physics_with_gradient,
                          "logged_only": [k_ for k_ in E12.PHYS_E11 if k_ not in physics_with_gradient],
                          "arm": args.arm, "seed": args.seed, "init": "random, no checkpoint",
                          "scales_from": args.scales_from, "data_scales": scales, "batch": BATCH,
                          "lr_rule": rule.state_dict()["config"], "lr_signal": "mean train loss of the arm (total)",
                          "schedule": "E13 adaptive rule (experiments v24), no final cool-down", "epochs": args.epochs,
                          "data_weight": DATA_WEIGHT, "physics_weight": 1.0 if args.arm == "all" else 0.0,
                          "tau": {"poisson": RF.TAU_P, "continuity": RF.TAU_C, "transport_mV": RF.TAU_T_MV},
                          "samples": P.SAMPLES, "centre": P.CENTRE, "loss": "plain mean of squares",
                          "validation": "195 val devices of base_fixed"},
               "epochs": []}
    v = validate(model, cohorts, st)
    show("epoch 0", v)
    history["epochs"].append({"epoch": 0, "val": v})
    best_pce, best_phys = math.inf, math.inf
    step = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = torch.randperm(len(train.d), generator=gen_cpu).to(dev)
        acc = {}
        for rows_ in order.split(BATCH):
            step += 1
            d, k = train.d[rows_], train.k[rows_]
            idx = P.draw(W, rows_, gen)
            ctx, pred, ref = RF.fields_and_refs(model, train, st, d, k)
            terms = {c: ((a - b) / scales[c]).square().mean() for c, a, b in zip(CHANNELS, pred, ref)}
            phys = RF.physics_terms(model, train, st, d, k, idx, ctx)
            phys = E12.split_terms(phys)
            if args.arm == "control":
                phys = {k_: t.detach() for k_, t in phys.items()}
            terms.update(phys)
            loss = DATA_WEIGHT * sum(terms[c] for c in CHANNELS)
            if args.arm == "all":
                loss = loss + E12.physics_loss(terms)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            set_lr(step - 1)
            opt.step()
            terms["total"] = loss
            for key, t in terms.items():
                acc[key] = acc.get(key, 0.) + float(t.detach())
            if step == 1:
                print("step 1 terms: " + " ".join(f"{k_}={float(t):.3g}" for k_, t in terms.items()), flush=True)
        train_terms = {key: t / steps_epoch for key, t in acc.items()}
        train_s = time.time() - t0
        lr_used = rule.lr_for(step - 1)
        decision = rule.end_epoch(epoch, train_terms["total"])
        lr = rule.lr_for(step)  # lr of the next step, as E12 logged sched.get_last_lr()
        v = validate(model, cohorts, st)
        print(f"epoch {epoch}/{args.epochs} [{args.arm}] lr {lr:.2e} ({train_s:.0f}s train, {time.time() - t0:.0f}s total) "
              "losses " + " ".join(f"{k_}={t:.4g}" for k_, t in train_terms.items()), flush=True)
        if decision:
            print(f"epoch {epoch} lr decision: " + json.dumps(decision), flush=True)
        show(f"epoch {epoch}", v)
        identity = E12.continuity_identity(train_terms)
        print(f"epoch {epoch} continuity identity |C_n - C_p| / C_n = {identity:.3e}", flush=True)
        history["epochs"].append({"epoch": epoch, "lr": lr, "lr_last_step": lr_used, "lr_decision": decision,
                                  "train_terms": train_terms, "val": v,
                                  "continuity_identity": identity,
                                  "seconds": time.time() - t0})
        history["lr_decisions"] = list(rule.decisions)
        ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), "lr_rule": rule.state_dict(),
              "epoch": epoch, "step": step, "stats": st.as_dict(), "arm": args.arm, "seed": args.seed}
        torch.save(ck, out / "last.pt")
        full = v["val195"]
        if full["pce"]["PCE_MAE_pp"] < best_pce:
            best_pce = full["pce"]["PCE_MAE_pp"]; torch.save(ck, out / "best_pce.pt")
            history["best_pce_epoch"] = epoch
        ph = full["phys"]["poisson"]["p95"] + full["phys"]["continuidad_n"]["p95"]
        if ph < best_phys:
            best_phys = ph; torch.save(ck, out / "best_phys.pt")
            history["best_phys_epoch"] = epoch
        if epoch % SNAPSHOT_EVERY == 0:
            torch.save(ck, out / f"ep{epoch}.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    (out / "DONE").write_text("ok\n")
    print(f"E13 {args.arm} DONE", flush=True)


if __name__ == "__main__":
    main()
