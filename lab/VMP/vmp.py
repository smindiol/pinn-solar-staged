"""VMP stage 1 r2 (data only, hard flatness, PCE-selected): learn the device state on the max-power/open-circuit window, then PCE/FF/Voc/Jsc.

User design (2026-11-18): train only around V_mp and Voc instead of the whole sweep. Data per device = V=0 plus the
LAST W=8 stored voltages of the dPV sweep (they contain V_mp and Voc: Voc is ~2 grid steps above V_mp, and dPV
stops one point after the crossing). No interpolation: every training state is a stored dPV state.
Window check (UJ/tcheck/window_check.py): PCE from V=0 + last 8 points vs full curve, rel. err median 3e-5, max 4e-4.

Model (input = configuration only, never stored fields):
  profile net  f(s, x_dev, v) -> z-scores of (phi, phi_n, phi_p, j_n, j_p)       s = x/L in [0,1], v = V / v_max
  voc net      g(x_dev)       -> z-score of Voc (places the evaluation window for unseen devices)
Units: phi, phi_n, phi_p dimensionless (V_th units, dPV); j = J_face / Jgen (dimensionless, O(1)); every channel is
then z-scored with mean/std over the TRAIN windows only, so every loss term is O(1).
Terminal current exactly as the reference evaluator (pce.terminal_current_stored): J = J0 * Jgen * mean_faces(j_n + j_p).
Evaluation on unseen devices: window = grid points 0.05*m, m = ceil(Voc_hat/0.05) - 7 .. ceil(Voc_hat/0.05), plus V=0;
metrics with pce.jv_summary on the predicted J (same function as the reference labels).
Loss weights (Optuna categorical): fixed (all 1), once (gradient-norm balance at step 0), every200 (rebalanced).
Split: the frozen per-DEVICE split of base_m6 (whole curves in one split) - selection on val, test read once.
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
sys.path.insert(0, str(HERE.parent / "UJ" / "ba"))
from train import Split, errors_and_metrics, METRICS, J0  # noqa: E402  (frozen split, labels, metrics)
from Staged_PINN_Solar import pce, weights  # noqa: E402

W = 8
STEP_V = 0.05
EXTRA = 1   # evaluation window goes 1 grid point past ceil(Voc_hat/0.05): with 0, devices whose predicted crossing
            # lies just above that point had no crossing (r2 trial 0: 25/175 -> 0, Voc MAE 202 -> 2.5 mV, check_window.py)
CHANNELS = ("phi", "phi_n", "phi_p", "jn", "jp")


def mlp(n_in, width, depth, n_out):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.Tanh()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class VMPNet(nn.Module):
    """r2: hard UJ current structure. j_n = (1-s) T + s(1-s) u, j_p = T - j_n (j in J/Jgen units), so
    j_n(1) = j_p(0) = 0 and j_n + j_p = T exactly; T(x_dev, v) never sees s (terminal current, Eq. 13 flat)."""

    def __init__(self, n_dev, width, depth):
        super().__init__()
        self.profile = mlp(n_dev + 2, width, depth, 4)          # z(phi), z(phi_n), z(phi_p), u
        self.t_head = mlp(n_dev + 1, width, depth, 1)           # T in J/(J0 Jgen) units, standardized
        self.voc = mlp(n_dev, width, max(2, depth // 2), 1)

    def terminal(self, x_dev, v, t_mean, t_std):
        return self.t_head(torch.cat((x_dev, v[:, None]), dim=1)).squeeze(-1) * t_std + t_mean

    def forward(self, s, x_dev, v, t_mean, t_std):
        out = self.profile(torch.cat((s[:, None], x_dev, v[:, None]), dim=1))
        T = self.terminal(x_dev, v, t_mean, t_std)
        jn = (1 - s) * T + s * (1 - s) * out[:, 3]
        return out[:, :3], jn, T - jn, T


def window_index(count):
    """Indices of V=0 plus the last W stored voltages (count = sweep length)."""
    return np.r_[0, np.arange(count - W, count)]


class TrainWindows:
    """Train targets on the window, standardized channel-wise on train only, resident on the device."""

    def __init__(self, split: Split, cache_path, args):
        with np.load(cache_path) as archive:
            order = {u: i for i, u in enumerate(archive["uid"].astype(str))}
            rows = [order[u] for u in split.uid]
            fields = {k: archive[k][rows] for k in ("phi", "phi_n", "phi_p")}
        c = split.cache
        idx = np.stack([window_index(k) for k in split.count])                      # [D, W+1]
        d = np.arange(len(split.uid))[:, None]
        jgen = c["Jgen"][:, None, None]
        raw = {
            "phi": fields["phi"][d, idx], "phi_n": fields["phi_n"][d, idx], "phi_p": fields["phi_p"][d, idx],
            "jn": c["Jn_face"][d, idx] / jgen, "jp": c["Jp_face"][d, idx] / jgen,
        }
        for k, v in raw.items():
            if not np.isfinite(v).all():
                raise ValueError(f"nonfinite train target {k}")
        self.mean = {k: float(v.mean()) for k, v in raw.items()}
        self.std = {k: float(v.std()) for k, v in raw.items()}
        t_raw = c["J_term"][d, idx] / (J0 * c["Jgen"][:, None])
        self.t_mean, self.t_std = float(t_raw.mean()), float(t_raw.std())
        voc = split.target[:, 1]
        self.voc_mean, self.voc_std = float(voc.mean()), float(voc.std())
        dev, dt = args.device, torch.float32
        self.z = {k: torch.as_tensor((v - self.mean[k]) / self.std[k], dtype=dt, device=dev) for k, v in raw.items()}
        self.t_z = torch.as_tensor((t_raw - self.t_mean) / self.t_std, dtype=dt, device=dev)    # [D, W+1]
        self.v = torch.as_tensor(c["V"][d, idx] / args.v_max, dtype=dt, device=dev)            # [D, W+1]
        self.nodes = torch.as_tensor(c["x"], dtype=dt, device=dev)                             # [D, 500]
        self.faces = torch.as_tensor(split.faces, dtype=dt, device=dev)                        # [D, 499]
        self.x = torch.as_tensor(split.x, dtype=dt, device=dev)
        self.voc_z = torch.as_tensor((voc - self.voc_mean) / self.voc_std, dtype=dt, device=dev)
        print("channel scales (train windows): " + ", ".join(
            f"{k} mean {self.mean[k]:.4g} std {self.std[k]:.4g}" for k in CHANNELS) +
            f", T mean {self.t_mean:.4g} std {self.t_std:.4g}, Voc mean {self.voc_mean:.4g} V std {self.voc_std:.4g} V",
            flush=True)

    def stats(self):
        return {"mean": self.mean, "std": self.std, "voc_mean": self.voc_mean, "voc_std": self.voc_std,
                "t_mean": self.t_mean, "t_std": self.t_std}


def batch_losses(model, tw: TrainWindows, ids, points, gen):
    """Per-term standardized MSE on B devices x (W+1) voltages x `points` random nodes/faces."""
    B, K = len(ids), W + 1
    node_i = torch.randint(0, tw.nodes.shape[1], (B, K, points), generator=gen, device=tw.nodes.device)
    face_i = torch.randint(0, tw.faces.shape[1], (B, K, points), generator=gen, device=tw.nodes.device)
    dd = ids[:, None, None]
    kk = torch.arange(K, device=ids.device)[None, :, None]
    s = torch.cat((tw.nodes[dd, node_i], tw.faces[dd, face_i]), dim=-1)                   # [B, K, 2P]
    x = tw.x[ids][:, None, None, :].expand(B, K, 2 * points, tw.x.shape[1])
    v = tw.v[ids][:, :, None].expand(B, K, 2 * points)
    phis, jn, jp, _ = model(s.reshape(-1), x.reshape(-1, tw.x.shape[1]), v.reshape(-1), tw.t_mean, tw.t_std)
    phis = phis.reshape(B, K, 2 * points, 3)
    jn, jp = jn.reshape(B, K, 2 * points), jp.reshape(B, K, 2 * points)
    terms = {}
    for c, name in enumerate(("phi", "phi_n", "phi_p")):
        terms[name] = torch.mean((phis[..., :points, c] - tw.z[name][dd, kk, node_i]) ** 2)
    for name, pred in (("jn", jn), ("jp", jp)):   # j in J/Jgen units -> z-score with the train channel scale
        z = (pred[..., points:] - tw.mean[name]) / tw.std[name]
        terms[name] = torch.mean((z - tw.z[name][dd, kk, face_i]) ** 2)
    t_z = model.t_head(torch.cat((tw.x[ids][:, None, :].expand(B, K, tw.x.shape[1]),
                                  tw.v[ids][:, :, None]), dim=-1)).squeeze(-1)
    terms["T"] = torch.mean((t_z - tw.t_z[ids]) ** 2)
    terms["voc"] = torch.mean((model.voc(tw.x[ids]).squeeze(-1) - tw.voc_z[ids]) ** 2)
    return terms


@torch.no_grad()
def predict_curves(model, split: Split, tw_stats, args):
    """Predicted (V window, J window) per device, window placed by the predicted Voc (no label access)."""
    dev, dt = args.device, torch.float32
    x = torch.as_tensor(split.x, dtype=dt, device=dev)
    voc_hat = (model.voc(x).squeeze(-1).double().cpu().numpy() * tw_stats["voc_std"] + tw_stats["voc_mean"])
    top = np.maximum(np.ceil(voc_hat / STEP_V - 1e-9).astype(int), W) + EXTRA
    volts = np.stack([np.r_[0, np.arange(t - W + 1 - EXTRA, t + 1)] * STEP_V for t in top])   # [D, W+1+EXTRA]
    # Hard flatness: j_n + j_p = T at every face, so the Eq. 13 face mean equals T exactly.
    D = len(split.uid)
    K = volts.shape[1]
    xv = x[:, None, :].expand(D, K, x.shape[1]).reshape(-1, x.shape[1])
    vv = torch.as_tensor((volts / args.v_max).reshape(-1), dtype=dt, device=dev)
    T = model.terminal(xv, vv, tw_stats["t_mean"], tw_stats["t_std"]).double().reshape(D, K).cpu().numpy()
    J = J0 * split.cache["Jgen"][:, None] * T
    return volts, J, voc_hat


def evaluate(model, split, tw_stats, args):
    volts, J, voc_hat = predict_curves(model, split, tw_stats, args)
    preds = np.array([[pce.jv_summary(v, j, split.p_in)[k] for k in METRICS] for v, j in zip(volts, J)])
    report = errors_and_metrics(split, preds, args.v_max)
    report["voc_head_mae_V"] = float(np.mean(np.abs(voc_hat - split.target[:, 1])))
    return report


def score_of(report, scale):
    maes = [report[k]["mae"] for k in METRICS]
    return math.inf if None in maes else float(sum(m / s for m, s in zip(maes, scale)))


def fit(params, train, val, tw, args, out: Path, log=print):
    torch.manual_seed(args.seed)
    model = VMPNet(train.x.shape[1], params["width"], params["depth"]).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"])
    per_epoch = math.ceil(len(train.uid) / args.batch)
    steps = args.epochs * per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=params["lr"] * 0.02)
    scale = train.target.std(axis=0)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    names = list(CHANNELS) + ["T", "voc"]
    lam = {k: 1.0 for k in names}
    best, best_step, best_ff, hist = math.inf, None, math.inf, []
    t0 = time.time()
    for step in range(steps):
        epoch, b = divmod(step, per_epoch)
        if b == 0:
            order = torch.as_tensor(np.random.default_rng([args.seed, epoch]).permutation(len(train.uid)),
                                    device=args.device)
        ids = order[b * args.batch:(b + 1) * args.batch]
        terms = batch_losses(model, tw, ids, args.points, gen)
        mode = params["weights"]
        if (mode == "once" and step == 0) or (mode == "every200" and step % 200 == 0):
            g = weights.term_gradients(terms, model.parameters())
            norms = {k: float(np.linalg.norm(g[k].astype(np.float64))) for k in names}
            ref = float(np.mean(list(norms.values())))
            lam = {k: (ref / norms[k] if norms[k] > 0 else 1.0) for k in names}
        opt.zero_grad(set_to_none=True)
        loss = sum(lam[k] * terms[k] for k in names)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        done = step + 1
        if done % args.eval_every == 0 or done == steps:
            model.eval()
            rep = evaluate(model, val, tw.stats(), args)
            model.train()
            sc = score_of(rep, scale)
            pce_mae = rep["pce"]["mae"] if rep["pce"]["mae"] is not None else math.inf
            ff_mae = rep["ff"]["mae"] if rep["ff"]["mae"] is not None else math.inf
            hist.append({"step": done, "score": sc, **{k: float(terms[k]) for k in names},
                         **{f"lam_{k}": lam[k] for k in names},
                         **{f"val_{k}_mae": rep[k]["mae"] for k in METRICS}})
            if pce_mae < best:   # r2: checkpoint selected by val PCE MAE (primary target), FF reported
                best, best_step, best_ff = pce_mae, done, ff_mae
                torch.save({"model": model.state_dict(), "params": params, "tw": tw.stats(),
                            "v_max": args.v_max, "n_dev": train.x.shape[1], "x_stats": train.stats}, out / "best.pt")
            log(f"  step {done}/{steps} val_score={sc:.4f} " +
                " ".join(f"{k}={rep[k]['mae']:.4g}" for k in METRICS) + f" ({time.time() - t0:.0f}s)")
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    return best, best_ff, best_step


def self_test():
    """Synthetic checks that can fail (L25): window, units round-trip, voltage placement."""
    assert list(window_index(20)) == [0] + list(range(12, 20))
    top = int(np.ceil(1.012 / STEP_V - 1e-9))
    assert top == 21 and abs(top * STEP_V - 1.05) < 1e-12           # first grid point above Voc
    rng = np.random.default_rng(0)
    a = rng.normal(3, 2, 1000)
    m, s = a.mean(), a.std()
    assert np.allclose(((a - m) / s) * s + m, a)
    net = VMPNet(5, 16, 2).double()
    sv = torch.tensor([0.0, 0.3, 1.0], dtype=torch.float64)
    xd = torch.randn(1, 5, dtype=torch.float64).expand(3, 5)
    vv = torch.full((3,), 0.7, dtype=torch.float64)
    _, jn, jp, T = net(sv, xd, vv, 0.4, 0.2)
    assert torch.allclose(jn + jp, T) and abs(float(jn[2])) < 1e-15 and abs(float(jp[0])) < 1e-15
    assert float(T.std()) < 1e-15                                     # T independent of s
    print("[self_test] PASS", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=os.environ.get("DPV_BASE_M6", str(Path.home() / "smindiola/data/base_m6/base_m6.h5")))
    root = Path.home() / "smindiola/runs/results/UJ_r0"
    p.add_argument("--cache-train", type=Path, default=root / "cache.npz")
    p.add_argument("--cache-val", type=Path, default=root / "cache_val.npz")
    p.add_argument("--cache-test", type=Path, default=root / "cache_test.npz")
    p.add_argument("--out", type=Path, default=Path.home() / "smindiola/runs/results/VMP")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--points", type=int, default=96)
    p.add_argument("--eval-every", type=int, default=1100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.smoke = bool(args.smoke)
    self_test()
    if args.smoke:
        args.epochs, args.trials, args.eval_every, args.out = 2, 2, 20, args.out.with_name("VMP_smoke")
    else:
        args.out = args.out.with_name(args.out.name + "_r2")
    args.out.mkdir(parents=True, exist_ok=True)
    args.dtype = "float64"
    split_args = argparse.Namespace(data=args.data, cache_train=args.cache_train, cache_val=args.cache_val,
                                    cache_test=args.cache_test, smoke=False)
    train = Split(split_args, "train")
    val = Split(split_args, "val", train.stats)
    args.v_max = float(np.max(train.cache["V"][train.valid]))
    tw = TrainWindows(train, args.cache_train, args)

    import optuna
    def objective(trial):
        params = {"width": trial.suggest_categorical("width", [64, 128, 256, 384, 512]),
                  "depth": trial.suggest_int("depth", 3, 8),
                  "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
                  "weights": trial.suggest_categorical("weights", ["fixed", "once", "every200"])}
        out = args.out / f"trial_{trial.number:02d}"
        out.mkdir(exist_ok=True)
        print(f"TRIAL {trial.number} {params}", flush=True)
        best, best_ff, step = fit(params, train, val, tw, args, out)
        trial.set_user_attr("best_step", step)
        print(f"TRIAL {trial.number} val PCE MAE {best:.5f}  FF MAE {best_ff:.5f} at step {step}", flush=True)
        return best, best_ff

    study = optuna.create_study(directions=["minimize", "minimize"], sampler=optuna.samplers.TPESampler(seed=args.seed),
                                study_name="vmp", storage=f"sqlite:///{args.out}/optuna.db", load_if_exists=False)
    study.optimize(objective, n_trials=args.trials)
    pareto = study.best_trials                      # (PCE MAE, FF MAE) Pareto front on val
    best = min(pareto, key=lambda t: t.values[0])    # pick the lowest val PCE MAE on the front
    print("PARETO " + "; ".join(f"#{t.number} pce {t.values[0]:.5f} ff {t.values[1]:.5f}" for t in pareto), flush=True)
    print(f"BEST trial {best.number} pce {best.values[0]:.5f} ff {best.values[1]:.5f} params {best.params}", flush=True)

    # Final: best checkpoint, val report, then TEST read once.
    ck = torch.load(args.out / f"trial_{best.number:02d}" / "best.pt", map_location=args.device, weights_only=False)
    model = VMPNet(ck["n_dev"], ck["params"]["width"], ck["params"]["depth"]).to(args.device)
    model.load_state_dict(ck["model"])
    model.eval()
    val_rep = evaluate(model, val, ck["tw"], args)
    if args.smoke:  # the smoke never reads test (test is read once, by the real run only)
        test_rep = val_rep
    else:
        test = Split(split_args, "test", train.stats)
        test_rep = evaluate(model, test, ck["tw"], args)
    trials = [{"number": t.number, "params": t.params, "values": t.values, **t.user_attrs} for t in study.trials]
    clean = lambda r: {k: v for k, v in r.items() if k != "abs_error_by_uid"}
    result = {"best_trial": best.number, "best_params": best.params, "trials": trials,
              "val": clean(val_rep), "test": clean(test_rep), "window": W, "epochs": args.epochs,
              "batch": args.batch, "points": args.points, "smoke": args.smoke}
    (args.out / "results.json").write_text(json.dumps(result, indent=1))
    for name, rep in (("VAL", val_rep),) + ((("TEST", test_rep),) if not args.smoke else ()):
        print(name + " " + "  ".join(f"{k}: MAE {rep[k]['mae']:.4g} R2 {rep[k]['r2']:.4f}" for k in METRICS)
              + f"  no-crossing {rep['n_no_crossing']}  Voc-head MAE {rep['voc_head_mae_V'] * 1e3:.1f} mV", flush=True)
    print("VMP DONE", flush=True)


if __name__ == "__main__":
    main()
