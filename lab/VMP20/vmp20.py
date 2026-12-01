"""VMP20 joint fine-tuning from VMP18 with dPV nodal increment supervision.

Builds on E9/E9b's voltage input and hard contacts, E9f's periodic gradient-norm
calibration, and VMP11/VMP18's discrete state. Joint training with same-side
nodal increments repeats no E-series arm and uses uniform edge weighting.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VMP18"))
import vmp18 as v18

v13, v11, v10, v6, v5, v3 = v18.v13, v18.v11, v18.v10, v18.v6, v18.v5, v18.v3
FIELDS = ("phi", "phi_n", "phi_p")
INCREMENTS = tuple(f"increment_{field}" for field in FIELDS)
BATCH, PHYS_DEV, EVERY = 16, 4, 100
LR, SEED, CAL_EVERY = 1e-4, 0, 50
M = {"pois": 0.7523719900957836, **v18.M}
SOURCE_STEP = 12200
MV = 1e3 * v3.VTH
BASE_TERMS, BASE_STATE, BASE_EVALUATE = v10.terms8, v10.state8, v11.evaluate11
BASE_METRIC_LINE = v11.metrics_line


class JointPair(v18.Pair):
    def __init__(self, baseline):
        super().__init__(baseline)
        self.requires_grad_(True)

    @property
    def voc_net(self):
        return self.baseline.voc_net


def same_side_edges(s, sj):
    left = s < sj[..., None]
    return left[..., 1:] == left[..., :-1]


def increment_loss(pred, target, s, sj, scale):
    """Mean normalized squared increment error on same-side edges, in kT."""
    keep = same_side_edges(s, sj)
    error = (pred.diff(dim=-1) - target.diff(dim=-1)) / scale
    return (error.square().masked_fill(~keep, 0).sum() / keep.sum()).float()


def increment_scales(train):
    square_sum = torch.zeros(3, dtype=torch.float64, device=train.x.device)
    count = torch.zeros((), dtype=torch.long, device=train.x.device)
    for ids in torch.arange(train.B.D, device=train.x.device).split(v18.CHUNK):
        d, k = v5.window_states(train, ids)
        keep = same_side_edges(train.B.S[d], train.sj[d])
        increments = train.B.POT[d, k].diff(dim=1)
        square_sum += increments.square().masked_fill(~keep[..., None], 0).sum((0, 1))
        count += keep.sum()
    if int(count) != train.B.D * v18.K * (v18.N - 2):
        raise ValueError("Expected one crossing edge per training state")
    scales = (square_sum / count).sqrt().tolist()
    if not all(math.isfinite(x) and x > 0 for x in scales):
        raise ValueError(f"Invalid train increment scales {scales}")
    return dict(zip(FIELDS, scales))


def terms20(model, data, st, ids, phys_dev, with_phys):
    def state_with_increments(model, data, d, v, st):
        state = BASE_STATE(model, data, d, v, st)
        target = data.B.POT[d, data.idx[ids].reshape(-1)]
        s, sj = data.B.S[d], data.sj[d]
        extra.update({name: increment_loss(pred, ref, s, sj, st.increment_scales_kT[field])
                      for name, field, pred, ref in zip(INCREMENTS, FIELDS, state[0], target.unbind(-1))})
        return state

    extra = {}
    with patch.object(v10, "state8", state_with_increments):
        terms, bc, terminal = BASE_TERMS(model, data, st, ids, phys_dev, with_phys)
    terms.update(extra)
    return terms, bc, terminal


def check_stats(expected, saved, name):
    if not isinstance(saved, dict) or saved.keys() != expected.keys():
        raise ValueError(f"{name} statistic keys disagree with train")
    for key, value in expected.items():
        actual = saved[key]
        if isinstance(value, dict):
            check_stats(value, actual, f"{name}.{key}")
        elif (type(actual) not in (int, float) or not math.isfinite(actual)
              or not math.isclose(value, actual, rel_tol=1e-7, abs_tol=1e-12)):
            raise ValueError(f"{name}.{key} disagrees with train: saved {actual}, recomputed {value}")


def load_joint(train):
    baseline_path = v18.RESULTS / "VMP13/phys_feat_on_ep1000/best.pt"
    source = v18.RESULTS / "VMP18/carrier_context_ep500/best.pt"
    reference, ref_stats = v18.load_reference(baseline_path, train)
    model = JointPair(reference.baseline)
    ck = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or type(ck.get("step")) is not int or ck["step"] != SOURCE_STEP:
        raise ValueError(f"Expected VMP18 selected checkpoint at step {SOURCE_STEP}")
    params = ck.get("model")
    if not isinstance(params, dict) or not all(
        isinstance(t, torch.Tensor) and t.dtype == torch.float32 and bool(t.isfinite().all())
        for t in params.values()
    ):
        raise ValueError("Invalid VMP18 parameter tensors")
    model.load_state_dict(params, strict=True)
    stats = v10.Stats8(train, torch.arange(train.B.D, device=train.x.device))
    check_stats(stats.as_dict(), vars(ref_stats), "VMP13")
    check_stats(stats.as_dict(), ck.get("stats"), "VMP18")
    check_stats(vars(ref_stats), ck["stats"], "VMP18 versus VMP13")
    vars(stats).update(ck["stats"])
    stats.increment_scales_kT = increment_scales(train)
    provenance = {}
    for label, path, step in (("baseline", baseline_path, v18.REF_STEP), ("source", source, SOURCE_STEP)):
        provenance.update({f"{label}_path": str(path), f"{label}_step": step,
                           f"{label}_sha256": sha256(path.read_bytes()).hexdigest()})
    return model, stats, ck["val"], provenance


def region_metrics(error2, increment2, sd, nodes, keep):
    def rmse(values, mask):
        total = np.where(mask[..., None], values, 0).sum(axis=1)
        count = mask.sum(axis=1, keepdims=True)
        return np.sqrt(np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0))

    metrics = {}
    for name, region in nodes:
        field_rmse = rmse(error2, region)
        edges = region[:, :-1] & region[:, 1:] & keep
        metrics[f"{name}_rmse_mV"] = field_rmse
        metrics[f"{name}_nrmse"] = field_rmse / sd
        metrics[f"{name}_increment_rmse_mV"] = rmse(increment2, edges)
    return metrics


def profile_metrics(profiles):
    pred, ref, s, sj, materials = (profiles[key] for key in ("pred", "ref", "s", "sj", "material"))
    error2, increment2 = (pred - ref)**2, (np.diff(pred, axis=1) - np.diff(ref, axis=1))**2
    sd = np.maximum(ref.std(axis=1), v18.NRMSE_FLOOR * MV)
    junction = np.abs(s - sj[:, None]) <= v13.HALF
    left = s < sj[:, None]
    keep = same_side_edges(s, sj)
    pooled = region_metrics(error2, increment2, sd, (("junction", junction), ("bulk", ~junction)), keep)
    if not all(np.isfinite(values).all() for values in pooled.values()):
        raise ValueError("Invalid pooled validation profile metrics")

    side_metrics = {}
    for side, mask in (("left", left), ("right", ~left)):
        regions = (("junction", junction & mask), ("bulk", ~junction & mask))
        metrics = region_metrics(error2, increment2, sd, regions, keep)
        flat = np.empty((len(s), len(FIELDS)), dtype=bool)
        extra = np.empty(flat.shape, dtype=int)
        for d, nodes in enumerate(mask):
            flat[d] = np.ptp(ref[d, nodes], axis=0) <= 0.01
            for col in range(len(FIELDS)):
                y, target = pred[d, nodes, col], ref[d, nodes, col]
                extra[d, col] = sum(max(0, len(find_peaks(sign * y, prominence=0.005)[0])
                                       - len(find_peaks(sign * target, prominence=0.005)[0])) for sign in (1, -1))
        side_metrics[side] = (dict(metrics, extra_extrema=extra), flat)

    def summarize(metrics, where):
        def stats(x):
            x = x[np.isfinite(x)]  # A side can have zero nodes or edges in a particular region.
            return {"n": len(x), "median": float(np.median(x)) if len(x) else None,
                    "p90": float(np.percentile(x, 90)) if len(x) else None}

        return {name: {field: stats(x[where[:, c], c]) for c, field in enumerate(FIELDS)}
                for name, x in metrics.items()}

    def groups(devices):
        where = np.broadcast_to(devices[:, None], (len(devices), len(FIELDS)))
        return {"pooled": summarize(pooled, where),
                "sides": {side: {"all": summarize(metrics, where), "flat": summarize(metrics, where & flat),
                                 "other": summarize(metrics, where & ~flat)}
                          for side, (metrics, flat) in side_metrics.items()}}

    overall = groups(np.ones(len(s), dtype=bool))
    return {"profiles_idx6": overall["pooled"], "profiles_by_side": overall["sides"],
            "profiles_by_material": {str(mat): groups(materials == mat) for mat in np.unique(materials)}}


@torch.no_grad()
def evaluate20(model, val, st, materials):
    """Capture the VMP11 stored window in UID order (bias in V, potentials in mV)."""
    B = val.B
    pred, jv, seen = [], [], []

    def capture_window(model, data, d, v, st):
        state = BASE_STATE(model, data, d, v, st)
        ids = d[::v18.K]
        k = val.idx[ids].reshape(-1)
        if data is not val or not torch.equal(v, B.V[d, k]):
            raise RuntimeError("VMP11 stored validation window changed")
        seen.append(ids)
        pot, jn, jp = state[:3]
        pred.append(torch.stack(pot, -1).reshape(-1, v18.K, v18.N, len(FIELDS))[:, 6].cpu().numpy() * MV)
        ref_j = (B.JN[d, k] + B.JP[d, k]).mean(-1)
        jsc = (B.JN[d, 0] + B.JP[d, 0]).mean(-1).abs()
        jv.append((100 * ((jn + jp).mean(-1) - ref_j).abs() / jsc).cpu().numpy())
        return state

    with patch.object(v10, "state8", capture_window):
        result = BASE_EVALUATE(model, val, st, v18.CHUNK)
    ids = torch.arange(B.D, device=val.x.device)
    if not seen or not torch.equal(torch.cat(seen), ids):
        raise RuntimeError("VMP11 validation window does not match the frozen UID order")
    k = val.idx[:, 6]
    profiles = dict(uid=np.asarray(B.uids), material=materials, s=B.S.cpu().numpy(), sj=val.sj.cpu().numpy(),
                    bias=B.V[ids, k].cpu().numpy() * v3.VTH, fields=np.asarray(FIELDS),
                    pred=np.concatenate(pred), ref=B.POT[ids, k].cpu().numpy() * MV)
    jv = np.concatenate(jv)
    if profiles["pred"].shape != profiles["ref"].shape or jv.size != B.D * v18.K:
        raise RuntimeError("Incomplete VMP11 validation window")
    if not all(np.isfinite(x).all() for x in (profiles["pred"], profiles["ref"], jv)):
        raise FloatingPointError("Nonfinite validation profiles or J–V error")
    result.update(profile_metrics(profiles))
    result["jv_over_jsc_pct"] = {"mean": float(jv.mean()), "p95": float(np.percentile(jv, 95))}
    json.dumps(result, allow_nan=False)
    return result, profiles


def increment_fixtures(device):
    s = torch.arange(6, dtype=torch.float64, device=device)[None, :] / 5
    sj = s.new_tensor([0.5])
    target = 2 * (s >= sj[:, None]).to(s.dtype)
    osc = s.new_tensor([[0, 1, 0, 0, 1, 0]])
    jump = (s >= sj[:, None]).to(s.dtype)
    for label, pred, expected in (("exact", target, 0), ("offset", target + 3, 0),
                                  ("oscillation", target + osc, 1), ("junction", target + jump, 0)):
        got = increment_loss(pred, target, s, sj, 1.0)
        torch.testing.assert_close(got, got.new_tensor(expected), rtol=0, atol=0, msg=f"Increment fixture {label}")


def shape_medians(ev):
    terms = ev["profiles_idx6"]["junction_increment_rmse_mV"]
    return np.array([terms[f]["median"] for f in FIELDS])


def preflight(model, train, val, st, materials, source_val, log):
    increment_fixtures(train.x.device)
    checks = v10.self_test(model, train, val, st, SimpleNamespace(arm="phys"), log)
    gen = torch.Generator(device=train.x.device).manual_seed(SEED)
    ids = torch.randperm(train.B.D, device=train.x.device, generator=gen)[:BATCH]
    profiles = [model.baseline.profile, *(branch.profile for branch in model.carriers)]
    blocks = [list(net.parameters()) for net in (*profiles, model.voc_net)]
    params = [p for block in blocks for p in block]
    if set(params) != set(model.parameters()) or len(set(params)) != len(params) or not all(p.requires_grad for p in params):
        raise RuntimeError("Expected three trainable profile networks and one trainable Vmp head")
    stops = np.cumsum([0, *(sum(p.numel() for p in block) for block in blocks)])

    torch.cuda.synchronize()
    started = time.monotonic()
    terms, bc, _ = v10.terms8(model, train, st, ids, PHYS_DEV, True)
    if not all(bool(t.isfinite()) for t in terms.values()) or not math.isfinite(bc) or bc >= 1e-6:
        raise FloatingPointError("Nonfinite initial batch loss or invalid contact rows")
    grads = v10.flat_grads(terms, params)
    norms = {name: float(np.linalg.norm(g)) for name, g in grads.items()}
    branch_terms = (*INCREMENTS, "vmp")
    branch_norms = {name: float(np.linalg.norm(grads[name][stops[i]:stops[i + 1]]))
                    for i, name in enumerate(branch_terms)}
    if not all(math.isfinite(g) and g > 0 for g in (*norms.values(), *branch_norms.values())):
        raise FloatingPointError(f"Invalid initial gradient norms: {norms}, branch norms: {branch_norms}")
    # Measure the inherited calibration and a backward pass without updating the checkpoint.
    ref = float(np.mean([norms[n] for n in v11.DATA]))
    lam = {n: min(max(ref / g, v10.LAM_MIN), v10.LAM_MAX) for n, g in norms.items()}
    sum(lam[n] * (0.05 * M[n] if n in M else 1.0) * t for n, t in terms.items()).backward()
    for group in (params[:-len(blocks[3])], blocks[3]):
        torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)
    del grads, terms
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    batch_seconds = time.monotonic() - started

    started = time.monotonic()
    model.eval()
    initial, profiles = evaluate20(model, val, st, materials)
    torch.cuda.synchronize()
    base = shape_medians(initial)
    if not np.isfinite(base).all() or not (base > 0).all():
        raise ValueError(f"Invalid initial junction increment RMSE {base}")
    observed = [initial["pred"]["mae_pp"], *(initial["profiles_idx6"]["junction_rmse_mV"][f]["median"]
                                             for f in v18.FIELDS)]
    recorded = [source_val["pred"]["mae_pp"], *(source_val["profiles_idx6"]["junction_rmse_mV"][f]["median"]
                                               for f in v18.FIELDS)]
    tolerance = np.array([2e-5, 2e-4, 2e-4])
    if (not np.isfinite(recorded).all() or np.any(np.abs(np.subtract(observed, recorded)) > tolerance)
            or np.any(np.abs(np.subtract(observed, [0.01084, 0.1121, 0.1039])) > tolerance)):
        raise RuntimeError(f"VMP18 initialization mismatch: observed {observed}, checkpoint {recorded}")
    checks.update({"increment_fixtures": "pass", "gradient_norms": norms, "relevant_branch_norms": branch_norms,
                   "initial_junction_increment_rmse_mV": dict(zip(FIELDS, base.tolist())),
                   "calibrated_batch_seconds": batch_seconds, "initial_eval_seconds": time.monotonic() - started,
                   "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
                   "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20})
    log(f"[VMP20 preflight] PCE {observed[0]:.5f} pp ({initial['pred']['rel_mean_pct']:.3f}% relative mean) | "
        f"junction phi_n/phi_p {observed[1]:.4f}/{observed[2]:.4f} mV")
    log(f"[VMP20 preflight] PASS {json.dumps(checks, allow_nan=False)}")
    return checks, initial, profiles


def metric_line(ev, start):
    summary = ev["profiles_idx6"]
    parts = [f"{region} {metric} mV " + " ".join(f"{f} {x['median']:.4g}/{x['p90']:.4g}"
             for f, x in summary[f"{region}_{metric}_mV"].items())
             for region in ("junction", "bulk") for metric in ("rmse", "increment_rmse")]
    return (BASE_METRIC_LINE(ev, start) + " | " + " | ".join(parts) + " (median/p90)"
            + f" | J–V/Jsc mean {ev['jv_over_jsc_pct']['mean']:.3f}%")


def run(args, model, train, val, st, materials, checks, initial, initial_profiles, meta):
    out, steps = args.out, meta["steps"]
    eval_count = math.ceil(steps / EVERY) + 1
    next_eval, best_step, best_score = 0, None, math.inf
    last_profiles = None
    base = shape_medians(initial)

    def scheduled_evaluation(net, data, stats):
        nonlocal next_eval, best_step, best_score, last_profiles
        if net is not model or data is not val or stats is not st or next_eval >= eval_count:
            raise RuntimeError("Unexpected VMP11 validation call")
        step = min(steps, next_eval * EVERY)
        ev, profiles = (initial, initial_profiles) if step == 0 else evaluate20(net, data, stats, materials)
        score = float((shape_medians(ev) / base).mean())
        if not math.isfinite(score):
            raise FloatingPointError(f"Invalid shape score at step {step}")
        ev["shape_score"] = score
        if step == 0:
            np.savez_compressed(out / "profiles_start.npz", **profiles)
        elif step >= meta["shape_eligible_step"] and score < best_score:
            torch.save({"model": net.state_dict(), "stats": stats.as_dict(), "val": ev, "step": step, "meta": meta},
                       out / "best_shape.pt")
            np.savez_compressed(out / "profiles_best_shape.npz", **profiles)
            best_score, best_step = score, step
        if step == steps:
            last_profiles = profiles
        next_eval += 1
        return ev

    def cached_split(root, split, specs=None):
        return {"train": train, "val": val}[split], None

    cli = [sys.argv[0], "--arm", "phys", "--out", str(out), "--epochs", str(args.epochs),
           "--batch", str(BATCH), "--phys-dev", str(PHYS_DEV), "--lr", str(LR), "--every", str(EVERY),
           "--cal-every", str(CAL_EVERY), "--seed", str(SEED), "--patience", str(steps + 1)]
    for name, value in M.items():
        cli.extend((f"--m-{name}", str(value)))
    # Load both Data13 objects and the VMP13 constructor before patching the VMP11 factories.
    with (patch.object(sys, "argv", cli), patch.object(v3, "load_split", cached_split),
          patch.object(v5, "Data5", lambda data, device: data), patch.object(v6, "VMP6Net", lambda n_x: model),
          patch.multiple(v10, Stats8=lambda data, ids: st, self_test=lambda *a: checks),
          patch.multiple(v11, evaluate11=scheduled_evaluation, metrics_line=metric_line)):
        v11.main()
    history = json.loads((out / "history.json").read_text())["hist"]
    expected = [min(steps, i * EVERY) for i in range(eval_count)]
    if (next_eval != eval_count or [r["step"] for r in history] != expected or last_profiles is None
            or best_step is None or not all((out / name).is_file() for name in ("best.pt", "last.pt"))):
        raise RuntimeError("VMP11 did not complete the required VMP20 evaluation schedule")
    np.savez_compressed(out / "profiles_last.npz", **last_profiles)
    done = f"[VMP20] VMP20 DONE {steps}/{steps} | best shape {best_step} (score {best_score:.5f}) | PCE best.pt"
    with (out / "log.txt").open("a") as log:
        log.write(done + "\n")
    print(done, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--out", type=Path, default=v18.RESULTS / "VMP20/joint_increment_ep300")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    args.out = args.out.expanduser()
    if args.epochs < (1 if args.preflight_only else 300):
        ap.error("evaluated runs require at least 300 epochs and preflight requires a positive epoch count")
    if args.out.exists() or args.out.is_symlink():
        ap.error(f"output already exists: {args.out}")
    if not torch.cuda.is_available():
        ap.error("the workstation CUDA device is required")

    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    root = v10.fixed_root()
    train, _, specs = v18.load_data(root, "train", 1566)
    val, materials, _ = v18.load_data(root, "val", 195, specs)
    if set(train.B.uids) & set(val.B.uids):
        raise ValueError("Frozen train and validation UIDs overlap")
    model, st, source_val, provenance = load_joint(train)
    steps = math.ceil(args.epochs * train.B.D / BATCH)
    modules = (v18, v13, v11, v10, v6, v5, v6.v4, v3, v3.dd, v3.pce, v6.weights,
               sys.modules[v3.load_split.__module__], sys.modules[v3.Scales.__module__])
    sources = [Path(m.__file__) for m in modules] + [Path(__file__), HERE / "run_ws.sh"]
    meta = {"experiment": "VMP20", **provenance, "split_sha256": v18.SPLIT_SHA,
            "train_devices": train.B.D, "val_devices": val.B.D, "epochs": args.epochs, "steps": steps,
            "shape_eligible_step": math.ceil(0.4 * steps), "trainable_profile_nets": 3, "trainable_vmp_head": True,
            "increment_scales_kT": st.increment_scales_kT, "increment_biases": v18.K, "m": M,
            "batch": BATCH, "phys_dev": PHYS_DEV, "lr": LR, "seed": SEED, "cal_every": CAL_EVERY, "eval_every": EVERY,
            "source_sha256s": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}}
    messages = []

    def log(msg):
        print(msg, flush=True)
        messages.append(msg)

    log(f"[VMP20] {json.dumps(meta, allow_nan=False)}")
    data_terms = v11.DATA + INCREMENTS
    with patch.multiple(v10, DATA=data_terms, terms8=terms20), patch.object(v11, "DATA", data_terms):
        checks, initial, profiles = preflight(model, train, val, st, materials, source_val, log)
        if args.preflight_only:
            return
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "log.txt").write_text("\n".join(messages) + "\n")
        run(args, model, train, val, st, materials, checks, initial, profiles, meta)


if __name__ == "__main__":
    main()
