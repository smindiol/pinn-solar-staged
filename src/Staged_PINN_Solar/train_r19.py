"""Training of the state network with the r19 loss (proposal r19: Eq. 19 Adam, Eq. 49 loss).

Per step: BATCH = 64 train MPP-window states (reshuffled every epoch with the seed's CPU generator);
  data     the five decoded outputs against the stored state on the 500 nodes / 499 faces, mean((e / s_c)^2) per
           channel with the fixed per-channel scales s_c read from --scales-from;
  physics  the Eq. 48 residuals at the 200 points of `sampling.draw` (seed's device generator), masked mean of
           squares (`physics_r19`);
  loss     Eq. 49: 10 sum(data) + w (L_P + L_C + L_Kn + L_Kp), w = 1 for arm 'all' and 0 for arm 'control' (which
           computes the physics terms for the record only); the hole continuity term is logged only.
Adam (lr, warm-up one epoch, cosine to LR_FLOOR x lr), gradient-norm clip 1. Validation every epoch on --validate
(val, or val+panel pooled as one set of 374): MSE, Eq. 48 residuals without tau and full-curve PCE. Writes into --out
(must not exist): history.json (rewritten every epoch), last.pt, best_pce.pt, best_phys.pt, epNNN.pt every
SNAPSHOT_EVERY epochs, and DONE.

Network float32, decoder and physics float64. Never reads the test split. Launch only through gpu_launch.sh on the
workstation, with the operator's authorization.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from . import dpv_device
from . import physics_r19 as P19
from .dpv_set import DeviceSet, fixed_root, load_devices, load_panel, split_refs
from .evaluation import CHANNELS, validate
from .sampling import draw, junction_nodes, transition_zones
from .state_decoder import DecoderScales, evaluate_at, fields_and_refs
from .state_network import StateNetwork

__provenance__ = {
    "revision": "research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r20.md",
    "sections": ["11"],
    "equations": ["19", "49"],
    "invariants": [
        "physics_terms_use_the_sampled_points_and_r19_residuals",
        "control_arm_has_no_physics_gradient",
        "schedule_is_one_epoch_warmup_then_cosine_to_floor",
        "out_directory_is_never_overwritten",
    ],
}

BATCH, LR_FLOOR, SNAPSHOT_EVERY, CLIP = 64, 0.02, 100, 1.0
ARMS = {"all": 1.0, "control": 0.0}


def physics_terms(model, data: DeviceSet, st: DecoderScales, d, idx, ctx) -> dict:
    """Masked mean squares of the Eq. 48 residuals at the sampled indices idx [M, SAMPLES] of states (rows d)."""
    B = data.B
    s_n = B.S[d].double().gather(1, idx).clone().requires_grad_()
    s_f = data.sf[d].double().gather(1, idx).clone().requires_grad_()

    def at(s):
        pot, (jn, jp) = evaluate_at(model, data, st, d, s, ctx)
        return pot[0], pot[1], pot[2], jn, jp

    r = P19.residuals(at, s_n, s_f, data.length[d].double(), ctx.m, B.G[d].double().gather(1, idx),
                      B.ND[d].double().gather(1, idx), B.GMAX[d].double()[:, None],
                      data.jgen[d].double()[:, None])
    jl, _ = junction_nodes(data, d)
    nodes, faces = P19.node_mask(idx, jl), P19.face_mask(idx, jl)
    return {key: P19.masked_mean_square(v, nodes if key.startswith(("poisson", "continuidad")) else faces)
            for key, v in r.items()}


def data_terms(pred, ref, scales) -> dict:
    return {c: ((a - b) / scales[c]).square().mean() for c, a, b in zip(CHANNELS, pred, ref)}


def schedule(steps_epoch: int, steps: int):
    def f(i):
        warm = min(1., (i + 1) / steps_epoch)
        return warm * (LR_FLOOR + (1 - LR_FLOOR) * .5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    return f


def show(tag, val):
    for name, s in val.items():
        p, m = s["pce"], s["mse"]
        print(f"[{tag} {name}] PCE MAE {p['PCE_MAE_pp']:.4f} pp (p95 {p['PCE_p95_pp']:.4f}) | rel mean "
              f"{p['PCE_rel_mean_pct']:.3f} % p95 {p['PCE_rel_p95_pct']:.3f} % max {p['PCE_rel_max_pct']:.2f} % | "
              f"within 1 % {p['within_1pct']}/{p['devices']} | Vmp MAE {p['Vmp_MAE_mV']:.2f} mV", flush=True)
        print(f"[{tag} {name}] MSE phi={m['phi']:.3e} phi_n={m['phi_n']:.3e} phi_p={m['phi_p']:.3e} kT^2 | "
              f"Jn={m['Jn']:.3e} Jp={m['Jp']:.3e} (mA/cm2)^2", flush=True)
        print(f"[{tag} {name}] physics " + " | ".join(
            f"{k}: med {v['median']:.2e} p95 {v['p95']:.2e} rmse {v['rmse']:.2e}" for k, v in s["phys"].items()),
            flush=True)


def load_sets(validate_on: str, device):
    """train, the validation cohorts and the train input specs (test is never read)."""
    root = fixed_root()
    refs, rows = split_refs(root, "train")
    specs = dpv_device.xi_specs(rows)
    train = DeviceSet(load_devices(refs, specs), device)
    val = DeviceSet(load_devices(split_refs(root, "val")[0], specs), device)
    if set(train.uids) & set(val.uids):
        raise ValueError("train and val overlap")
    cohorts = (val,)
    if validate_on == "val374":
        seen = {u.rsplit("/", 1)[-1] for u in train.uids + val.uids}
        cohorts = (val, load_panel(specs, seen, device))
    return train, cohorts, specs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", choices=tuple(ARMS), required=True)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--scales-from", required=True, help="history.json whose fixed data scales are reused")
    ap.add_argument("--validate", choices=("val195", "val374"), default="val195")
    ap.add_argument("--experiment", required=True, help="experiment id recorded in history.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda"
    train, cohorts, _ = load_sets(args.validate, dev)
    st = DecoderScales(train)
    lo, hi = transition_zones(train)
    print(f"train {train.B.D} devices / {len(train.d)} states; validation {sum(c.B.D for c in cohorts)} devices",
          flush=True)

    torch.manual_seed(args.seed)
    model = StateNetwork(train.x.shape[1]).to(dev)
    gen_cpu = torch.Generator().manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    scales = json.loads(Path(args.scales_from).read_text())["config"]["data_scales"]
    params = model.trained_parameters()
    for name, p in model.named_parameters():
        p.requires_grad_(not name.startswith("baseline.voc_net."))
    steps_epoch = math.ceil(len(train.d) / BATCH); steps = steps_epoch * args.epochs
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule(steps_epoch, steps))
    weight = ARMS[args.arm]
    print(f"{args.experiment} arm {args.arm} seed {args.seed}; trained params {sum(p.numel() for p in params)}; "
          f"batch {BATCH}; {steps_epoch} steps/epoch; lr {args.lr} warm-up 1 epoch, cosine to {LR_FLOOR * args.lr:.1e}; "
          f"tau P={P19.TAU_P} C={P19.TAU_C} K={P19.TAU_K}; data weight {P19.DATA_WEIGHT}, physics weight {weight}",
          flush=True)
    history = {"config": {"experiment": args.experiment, "proposal": __provenance__["revision"],
                          "physics_terms_with_gradient": list(P19.GRADIENT_TERMS), "logged_only": ["continuidad_p"],
                          "arm": args.arm, "seed": args.seed, "init": "random, no checkpoint",
                          "scales_from": args.scales_from, "data_scales": scales, "batch": BATCH, "lr": args.lr,
                          "schedule": f"warm-up 1 epoch, cosine to {LR_FLOOR} x lr", "epochs": args.epochs,
                          "data_weight": P19.DATA_WEIGHT, "physics_weight": weight,
                          "tau": {"poisson": P19.TAU_P, "continuity": P19.TAU_C, "transport": P19.TAU_K},
                          "decoder_scales": st.as_dict(), "validation": args.validate},
               "epochs": []}
    v = validate(model, cohorts, st)
    show("epoch 0", v)
    history["epochs"].append({"epoch": 0, "val": v})
    best_pce = best_phys = math.inf
    step = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = torch.randperm(len(train.d), generator=gen_cpu).to(dev)
        acc = {}
        for rows_ in order.split(BATCH):
            step += 1
            d, k = train.d[rows_], train.k[rows_]
            idx = draw(lo, hi, rows_, gen)
            ctx, pred, ref = fields_and_refs(model, train, st, d, k)
            terms = data_terms(pred, ref, scales)
            phys = physics_terms(model, train, st, d, idx, ctx)
            loss = P19.total_loss(terms, phys, weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            opt.step(); sched.step()
            terms.update(phys); terms["total"] = loss
            for key, t in terms.items():
                acc[key] = acc.get(key, 0.) + float(t.detach())
            if step == 1:
                print("step 1 terms: " + " ".join(f"{k_}={float(t):.3g}" for k_, t in terms.items()), flush=True)
        train_terms = {key: t / steps_epoch for key, t in acc.items()}
        train_s = time.time() - t0
        v = validate(model, cohorts, st)
        lr = sched.get_last_lr()[0]
        print(f"epoch {epoch}/{args.epochs} step {step}/{steps} [{args.arm}] lr {lr:.2e} ({train_s:.0f}s train, "
              f"{time.time() - t0:.0f}s total) losses " + " ".join(f"{k_}={t:.4g}" for k_, t in train_terms.items()),
              flush=True)
        show(f"epoch {epoch}", v)
        history["epochs"].append({"epoch": epoch, "lr": lr, "train_terms": train_terms, "val": v,
                                  "seconds": time.time() - t0})
        ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
              "epoch": epoch, "step": step, "stats": st.as_dict(), "arm": args.arm, "seed": args.seed}
        torch.save(ck, out / "last.pt")
        full = next(iter(v.values()))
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
    print(f"{args.experiment} {args.arm} seed {args.seed} DONE", flush=True)


if __name__ == "__main__":
    main()
