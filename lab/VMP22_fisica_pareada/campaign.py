"""VMP20 physical-loss ablations with exact epochs and persistent telemetry."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VMP20"))
import vmp20 as v20

v3, v5, v10, v11, v18 = v20.v3, v20.v5, v20.v10, v20.v11, v20.v18
PHYSICS = ("pois", "sg", "cont")
DATA = (*v11.DATA, *v20.INCREMENTS)
FIELDS = (*v20.FIELDS, "Jn", "Jp")
BATCH, PHYS_DEV = v20.BATCH, v20.PHYS_DEV
ARMS = {"all": PHYSICS, **{
    "-".join(terms): terms
    for size in (1, 2) for terms in itertools.combinations(PHYSICS, size)
}, "none": ()}
TERMS = (*DATA, *PHYSICS)
RAW_BYTES_PER_STATE = 8 * (3 * 500 + 2 * 499 + 498 + 2 * 499 + 2 * 498 + 6 + 4)
EARLY_START, EARLY_PATIENCE = 600, 100
EARLY_RELATIVE_DELTA = 0.001


def append_json(path, row):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def save_checkpoint(path, value):
    pending = path.with_suffix(".tmp")
    torch.save(value, pending)
    pending.replace(path)


def np_cpu(tensor):
    return tensor.detach().cpu().numpy()


def write_arrays(group, named):
    for name, value in named.items():
        group.create_dataset(name, data=value, compression="lzf", shuffle=True)


def state_arrays(data, d, k, state, residuals):
    pot, jn, jp = state[:3]
    j = (jn + jp).mean(-1) * v3.J0
    return {
        "device": np_cpu(d), "bias_index": np_cpu(k),
        "potentials_dpv_units": np_cpu(torch.stack(pot, -1)),
        "Jn_dpv_units": np_cpu(jn), "Jp_dpv_units": np_cpu(jp),
        "J_terminal_Acm2": np_cpu(j),
        **{f"scaled_{name}": np_cpu(rows) for name, rows in residuals.items()},
    }


def residuals_for(data, d, k, state):
    pot, jn, jp = state[:3]
    return v3.phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=jn, Jp=jp,
                             **v3.state_args(data, d, k))


class Totals:
    def __init__(self):
        self.sums = {}
        self.counts = {}

    def add(self, name, total, count):
        self.sums[name] = self.sums.get(name, 0.) + float(total)
        self.counts[name] = self.counts.get(name, 0) + count

    def means(self):
        means = {k: v / self.counts[k] for k, v in self.sums.items()}
        if not all(math.isfinite(v) for v in means.values()):
            raise FloatingPointError("Nonfinite recorded metrics")
        return means


class Plateau:
    """Stop after a sustained plateau across the three validation criteria."""

    def __init__(self, start=EARLY_START, patience=EARLY_PATIENCE, relative_delta=EARLY_RELATIVE_DELTA):
        self.start = start
        self.patience = patience
        self.relative_delta = relative_delta
        self.reference = {}
        self.last_progress = start

    def observe(self, epoch, scores):
        if epoch <= self.start:
            self.reference = {key: min(value, self.reference.get(key, math.inf))
                              for key, value in scores.items()}
            return {"monitoring": False, "stagnant_epochs": 0, "improved": [], "stop": False}
        improved = [key for key, value in scores.items()
                    if value < self.reference[key] * (1 - self.relative_delta)]
        if improved:
            self.reference.update({key: scores[key] for key in improved})
            self.last_progress = epoch
        stagnant = epoch - self.last_progress
        return {"monitoring": True, "stagnant_epochs": stagnant, "improved": improved,
                "stop": stagnant >= self.patience}


def add_errors(totals, arrays, target_pot, target_jn, target_jp, equations):
    for k, name in enumerate(v20.FIELDS):
        error = (arrays["potentials_dpv_units"][..., k] - target_pot[..., k]) * v20.MV
        totals.add(f"{name}_MSE_mV2", np.square(error).sum(), error.size)
    for name, target in (("Jn", target_jn), ("Jp", target_jp)):
        error = (arrays[f"{name}_dpv_units"] - target) * (1000 * v3.J0)
        totals.add(f"{name}_MSE_mAcm2", np.square(error).sum(), error.size)
    reference = (target_jn + target_jp).mean(-1) * v3.J0
    delta = 1000 * np.abs(arrays["J_terminal_Acm2"] - reference)
    totals.add("JV_MAE_mAcm2", delta.sum(), delta.size)
    for scale, rows in equations.items():
        for name, value in rows.items():
            bins = [(name, value)]
            if name in ("sg", "cont"):
                bins += [(f"{name}_n", value[:, :value.shape[1]//2]),
                         (f"{name}_p", value[:, value.shape[1]//2:])]
            if name == "bc":
                bins += [("bc_majority_robin", value[:, [0, 3]])]
            for label, part in bins:
                totals.add(f"{scale}_{label}_MAE", np.abs(part).sum(), part.size)


@torch.no_grad()
def observe(data, d, k, state, totals, group=None, *, lean=False):
    rows = {}
    if not lean:
        rows = residuals_for(data, d, k, state)
        raw = v11.raw_residuals(rows, *state[0], v3.state_args(data, d, k))
    arrays = state_arrays(data, d, k, state, rows)
    targets = [np_cpu(t[d, k]) for t in (data.B.POT, data.B.JN, data.B.JP)]
    equations = {} if lean else {label: {key: np_cpu(t) for key, t in values.items()}
                                 for label, values in (("scaled", rows), ("raw", raw))}
    add_errors(totals, arrays, *targets, equations)
    if group is not None:
        write_arrays(group, arrays)
    return arrays, targets, equations


def units(totals):
    values = totals.means()
    values.update({name.replace("_MSE_", "_RMSE_"): math.sqrt(value)
                   for name, value in tuple(values.items()) if "_MSE_" in name})
    return values


def capture_terms(model, train, stats, ids, physical):
    captured = {}
    state8 = v20.BASE_STATE
    original_residuals = v3.phys_residuals
    original_voc = model.voc

    def state(*args):
        result = state8(*args)
        captured["state"] = result
        return result

    def head(x):
        result = original_voc(x)
        captured["head"] = result
        return result

    # Reuse the existing objective including all three diagnostics. With no physical
    # feedback, its residual graph can be detached entirely as in VMP21.
    residuals = original_residuals if physical else torch.no_grad()(original_residuals)
    with (patch.object(v20, "BASE_STATE", state), patch.object(model, "voc", head),
          patch.object(v3, "phys_residuals", residuals)):
        terms, _, _ = v20.terms20(model, train, stats, ids, PHYS_DEV, True)
    if set(terms) != set(TERMS) or set(captured) != {"state", "head"}:
        raise RuntimeError("Changed VMP20 loss or output layout")
    return terms, captured


def weights_for(step, terms, active, params, old, warm):
    names = (*DATA, *active)
    if (step - 1) % v20.CAL_EVERY:
        return old, None
    grads = v10.flat_grads({n: terms[n] for n in names}, params)
    norms = {n: float(np.linalg.norm(g)) for n, g in grads.items()}
    if any(not math.isfinite(x) or x <= 0 for x in norms.values()):
        raise FloatingPointError(f"Invalid gradient norms at step {step}: {norms}")
    reference = float(np.mean([norms[n] for n in DATA]))
    clip = lambda x: min(max(x, v10.LAM_MIN), v10.LAM_MAX)
    proposal = {n: clip(reference / norms[n]) if n in norms else 0. for n in TERMS}
    lam = {n: clip(.9 * old[n] + .1 * proposal[n]) if old and n in names else proposal[n] for n in TERMS}
    effective = {n: lam[n] * v20.M.get(n, 1) * (warm if n in PHYSICS else 1) for n in TERMS}
    return lam, {"step": step, "reference_norm": reference, "gradient_norm": norms,
                 "proposed_lambda": proposal, "lambda": lam, "effective_lambda": effective,
                 "weighted_gradient_norm": {n: effective[n] * g for n, g in norms.items()}}


@torch.no_grad()
def validate(model, data, stats, archive=None, *, lean=False, profile_report=None, curves=None):
    """Evaluate the stored sweep and head window, optionally exposing rows for the final report."""
    model.eval()
    valid = torch.as_tensor(np.arange(data.B.Vmax) < data.count[:, None], device=data.x.device)
    if not torch.equal(valid, data.B.VM):
        raise ValueError("Unexpected validation voltage mask")
    d_all, k_all = valid.nonzero(as_tuple=True)
    common = torch.zeros_like(valid).scatter_(1, data.idx, True)
    totals = {name: Totals() for name in ("full", "mpp", "outside_mpp")}
    predicted = np.full(tuple(valid.shape), np.nan)
    reference = np.full_like(predicted, np.nan)
    head = np_cpu(model.voc(data.x)).reshape(-1) * stats.vmp_std + stats.vmp_mean
    if archive is not None:
        write_arrays(archive, {"vmp_head_V": head})
    for i, (d, k) in enumerate(zip(d_all.split(96), k_all.split(96), strict=True)):
        state = v20.BASE_STATE(model, data, d, data.B.V[d, k], stats)
        group = archive.create_group(f"states_{i:03d}") if archive is not None else None
        arrays, targets, equations = observe(data, d, k, state, totals["full"], group, lean=lean)
        predicted[arrays["device"], arrays["bias_index"]] = arrays["J_terminal_Acm2"]
        reference[arrays["device"], arrays["bias_index"]] = (targets[1] + targets[2]).mean(-1) * v3.J0
        in_mpp = np_cpu(common[d, k])
        if profile_report is not None:
            profile_report(arrays, targets, in_mpp)
        for name, mask in (("mpp", in_mpp), ("outside_mpp", ~in_mpp)):
            if mask.any():
                add_errors(totals[name], {n: x[mask] for n, x in arrays.items()},
                           *(v[mask] for v in targets),
                           {scale: {k: v[mask] for k, v in cols.items()} for scale, cols in equations.items()})
    indices = np_cpu(data.idx)
    device = np.arange(data.B.D)[:, None]
    _, pce = v5.window_power(data.window_volts, predicted[device, indices], data.p_in)
    target_pce = 100 * np.asarray(data.target[:, 0])
    readings = {k: [] for k in ("pce", "vmax", "jsc", "voc", "ff")}
    if not lean:
        terminal = []
        for i, count in enumerate(data.count):
            v = data.volts[i, :count]
            a = v3.pce.jv_summary(v, predicted[i, :count], data.p_in[i])
            b = v3.pce.jv_summary(v, reference[i, :count], data.p_in[i])
            for key in readings:
                readings[key].append(abs(a[key] - b[key]))
            if curves is not None:
                terminal.append((a, b))
        if curves is not None:
            curves.update(predicted=predicted, reference=reference, head=head, terminal=terminal)
    metrics = {k: units(a) for k, a in totals.items()}
    if not lean:
        factors = {"pce": 100., "vmax": 1000., "jsc": .1, "voc": 1000., "ff": 100.}
        for key, values in readings.items():
            finite = np.asarray(values)[np.isfinite(values)]
            metrics["full"][f"{key}_error_MAE"] = float(finite.mean() * factors[key]) if len(finite) else None
            metrics["full"][f"{key}_n_defined"] = len(finite)
    metrics["mpp"]["pce_error_pp"] = float(np.mean(np.abs(100 * pce - target_pce)))
    metrics["mpp"]["vmp_head_error_mV"] = float(1000 * np.abs(head - data.vmp).mean())
    head_pce = v20.v6.evaluate6(model, data, stats, v18.CHUNK)["pred"]
    metrics["mpp"]["head_window_pce_error_pp"] = head_pce["mae_pp"]
    metrics["mpp"]["head_window_pce_rel_mean_pct"] = head_pce["rel_mean_pct"]
    if archive is not None:
        write_arrays(archive, {"J_terminal_Acm2": predicted})
    return metrics


def validation_scores(metrics, initial, profile_keys, stats):
    mpp = metrics["mpp"]
    score = (mpp["head_window_pce_error_pp"] / (v3.UNIT["pce"] * stats.pce_std)
             + .2 * mpp["vmp_head_error_mV"] / (1000 * stats.vmp_std))
    profiles = float(np.mean([metrics["full"][k] / initial["full"][k] for k in profile_keys]))
    return {"best": score, "best_jv": mpp["JV_MAE_mAcm2"], "best_profiles": profiles}


def restore_checkpoint(out, config, model, stats, optimizer, scheduler, rng, best, plateau):
    checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    expected = json.loads(json.dumps(config))
    if (json.loads(json.dumps(checkpoint["config"])) != expected
            or json.loads((out / "config.json").read_text()) != expected):
        raise ValueError("Checkpoint and requested training configuration differ")
    v20.check_stats(stats.as_dict(), checkpoint["stats"], str(out / "last.pt"))
    epoch, step = checkpoint["epoch"], checkpoint["step"]
    if (not 0 < epoch < config["epochs"] or step != epoch * config["updates_per_epoch"]
            or checkpoint["scheduler"]["last_epoch"] != step or not checkpoint["optimizer"]["state"]):
        raise ValueError("Expected a complete checkpoint before the last planned epoch")
    history = [json.loads(line) for line in (out / "epochs.jsonl").read_text().splitlines()]
    if ([(row["epoch"], row["step"]) for row in history]
            != [(i, i * config["updates_per_epoch"]) for i in range(epoch + 1)]
            or history[-1]["validation"] != checkpoint["validation"]):
        raise ValueError("Epoch history does not end at the checkpoint")
    lambdas = [json.loads(line) for line in (out / "lambdas.jsonl").read_text().splitlines()]
    if ([row["step"] for row in lambdas] != list(range(1, step + 1, config["calibration_every_updates"]))
            or lambdas[-1]["lambda"] != checkpoint["lambda"]):
        raise ValueError("Lambda history does not end at the checkpoint")
    initial = history[0]["validation"]
    profile_keys = tuple(k for k in initial["full"] if "_RMSE_" in k)
    for row in history[config["checkpoint_eligible_epoch"]:]:
        scores = validation_scores(row["validation"], initial, profile_keys, stats)
        selected = [tag for tag, value in scores.items() if value < best[tag]]
        if selected != row["selected_checkpoints"] or plateau.observe(row["epoch"], scores) != row["early_stop"]:
            raise ValueError(f"Selection or plateau history differs at epoch {row['epoch']}")
        best.update({tag: scores[tag] for tag in selected})
    if history[-1]["early_stop"] != checkpoint["early_stop"] or (checkpoint["early_stop"] or {}).get("stop"):
        raise ValueError("Checkpoint is terminal or has a different plateau state")
    for tag, value in best.items():
        if math.isfinite(value):
            saved = torch.load(out / f"{tag}.pt", map_location="cpu", weights_only=True)
            if validation_scores(saved["validation"], initial, profile_keys, stats)[tag] != value:
                raise ValueError(f"Saved selection differs for {tag}")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    rng.set_state(checkpoint["shuffle"])
    return initial, epoch, step, checkpoint["lambda"]


def run_arm(args, train, val, model, stats, source, check, out):
    active = ARMS[args.arm]
    seed = getattr(args, "seed", 0)
    lean = getattr(args, "lean_report", False)
    steps_per_epoch = math.ceil(train.B.D / BATCH)
    steps = steps_per_epoch * args.epochs
    warm_steps = min(500, steps // 10)
    eligible_epoch = math.ceil(.4 * args.epochs)
    params = list(model.parameters())
    voc_params = list(model.voc_net.parameters())
    voc_ids = {id(p) for p in voc_params}
    profile_params = [p for p in params if id(p) not in voc_ids]
    rng = torch.Generator(device=train.x.device).manual_seed(seed)
    optimizer = torch.optim.Adam(params, lr=v20.LR)

    def schedule(i):
        return min(1., (i + 1) / warm_steps) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(i, steps) / steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    lam = {}
    best = {"best": math.inf, "best_jv": math.inf, "best_profiles": math.inf}
    plateau = Plateau()
    stop_reason = "epoch_budget"
    config = {"arm": args.arm, "active_physics": active, "losses": list(TERMS),
              "batch": BATCH, "physics_devices_per_batch": PHYS_DEV, "epochs": args.epochs,
              "updates_per_epoch": steps_per_epoch, "seed": seed, "archive": args.archive,
              "checkpoint_eligible_epoch": eligible_epoch,
              "calibration_every_updates": v20.CAL_EVERY, "fixed_split_sha256": v18.SPLIT_SHA,
              "early_stop": {"start_epoch": plateau.start, "patience_epochs": plateau.patience,
                             "relative_delta": plateau.relative_delta,
                             "criteria": ["PCE_and_Vmp_score", "JV_MAE_MPP", "five_full_profiles"]},
              "source": source, "preflight": check}
    if lean:
        config["lean_report"] = True
    if getattr(args, "resume", False):
        initial, start_epoch, step, lam = restore_checkpoint(
            out, config, model, stats, optimizer, scheduler, rng, best, plateau)
        print(f"{args.arm} | resuming seed {seed} after epoch {start_epoch}, update {step}", flush=True)
    else:
        with h5py.File(out / "reference.h5", "x") as h:
            for name, data in (("train", train), ("validation", val)):
                g = h.create_group(name)
                g.create_dataset("uid", data=data.B.uids, dtype=h5py.string_dtype())
                write_arrays(g, {"voltage_V": data.volts, "window_indices": np_cpu(data.idx),
                                 "counts": np.asarray(data.count), "node_s": np_cpu(data.B.S),
                                 "face_s": np_cpu(data.sf), "junction_s": np_cpu(data.sj)})
        (out / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
        initial = validate(model, val, stats, lean=lean)
        start_epoch, step = 0, 0
        append_json(out / "epochs.jsonl", {"epoch": 0, "step": 0, "validation": initial})
    profile_keys = tuple(k for k in initial["full"] if "_RMSE_" in k)
    if len(profile_keys) != 5 or any(initial["full"][k] <= 0 for k in profile_keys):
        raise ValueError("Expected five nonzero initial full-profile errors")
    for epoch in range(start_epoch + 1, args.epochs + 1):
        order = torch.randperm(train.B.D, device=train.x.device, generator=rng)
        losses, diagnostics = Totals(), Totals()
        path = out / f"epoch_{epoch:04d}.partial.h5"
        archive = h5py.File(path, "x") if args.archive == "full" else None
        try:
            model.train()
            for ids in order.split(BATCH):
                step += 1
                terms, captured = capture_terms(model, train, stats, ids, active)
                term_values = {n: float(t.detach()) for n, t in terms.items()}
                if any(not math.isfinite(t) for t in term_values.values()):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                warm = min(1., .05 + .95 * (step - 1) / warm_steps)
                lam, record = weights_for(step, terms, active, params, lam, warm)
                if record is not None:
                    append_json(out / "lambdas.jsonl", {"epoch": epoch, **record})
                effective = {n: lam[n] * v20.M.get(n, 1.) * (warm if n in PHYSICS else 1.) for n in TERMS}
                state = captured["state"]
                if not lean:
                    d, k = v5.window_states(train, ids)
                    states = len(d)
                    group = archive.create_group(f"step_{step:06d}") if archive is not None else None
                    if group is not None:
                        write_arrays(group, {"vmp_head_V": np_cpu(captured["head"]).reshape(-1) * stats.vmp_std + stats.vmp_mean})
                    batch_metrics = Totals()
                    for i in range(0, states, 96):
                        sl = slice(i, i + 96)
                        part = ([p[sl] for p in state[0]], state[1][sl], state[2][sl])
                        target_group = group.create_group(f"states_{i:03d}") if group is not None else None
                        observe(train, d[sl], k[sl], part, batch_metrics, target_group)
                    for n, value in batch_metrics.sums.items():
                        diagnostics.add(n, value, batch_metrics.counts[n])
                optimizer.zero_grad(set_to_none=True)
                loss = sum(effective[n] * terms[n] for n in (*DATA, *active))
                loss.backward()
                norms = {name: float(torch.nn.utils.clip_grad_norm_(block, 1., error_if_nonfinite=True))
                         for name, block in (("profile", profile_params), ("vmp_head", voc_params))}
                lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                for n, value in term_values.items():
                    count = min(len(ids), PHYS_DEV) if n in PHYSICS else len(ids)
                    losses.add(n, value * count, count)
                if archive is not None:
                    archive.flush()
                if not lean:
                    append_json(out / "steps.jsonl", {
                        "epoch": epoch, "step": step, "devices": len(ids), "physics_devices": min(len(ids), PHYS_DEV),
                        "loss": term_values, "effective_lambda": effective, "lr": lr, "clip_norm_before": norms,
                        "total_objective": float(loss.detach()), "predictions_and_residuals": units(batch_metrics),
                    })
                del terms, captured, state, loss
            metrics = validate(model, val, stats, archive.create_group("validation") if archive is not None else None,
                               lean=lean)
        finally:
            if archive is not None:
                archive.close()

        pce = metrics["mpp"]["head_window_pce_error_pp"]
        scores = validation_scores(metrics, initial, profile_keys, stats)
        jv, profiles = scores["best_jv"], scores["best_profiles"]
        improved = [name for name, value in scores.items() if epoch >= eligible_epoch and value < best[name]]
        plateau_state = plateau.observe(epoch, scores) if epoch >= eligible_epoch else None
        early = plateau_state is not None and plateau_state["stop"] and epoch < args.epochs
        final_epoch = early or epoch == args.epochs
        if archive is not None:
            path.replace(out / f"epoch_{epoch:04d}.h5")
        elif not lean and (improved or final_epoch):
            # Compact archives save the complete validation prediction for retained
            # checkpoints. Re-read at identical weights only when retaining one.
            with h5py.File(out / "checkpoint_validation.tmp", "w") as h:
                validate(model, val, stats, h)
            for tag in (*improved, *(("last",) if final_epoch else ())):
                shutil.copyfile(out / "checkpoint_validation.tmp", out / f"{tag}_validation.h5")
            (out / "checkpoint_validation.tmp").unlink()
        checkpoint = {"epoch": epoch, "step": step, "model": model.state_dict(), "stats": stats.as_dict(),
                      "validation": metrics, "config": config}
        for name in improved:
            best[name] = scores[name]
            save_checkpoint(out / f"{name}.pt", checkpoint)
        save_checkpoint(out / "last.pt", {**checkpoint, "optimizer": optimizer.state_dict(),
                                          "scheduler": scheduler.state_dict(), "lambda": lam, "shuffle": rng.get_state(),
                                          "early_stop": plateau_state})
        append_json(out / "epochs.jsonl", {
            "epoch": epoch, "step": step, "train_devices": len(order), "train_objective_terms": losses.means(),
            **({} if lean else {"train_prediction_and_residuals": units(diagnostics)}), "validation": metrics,
            "selected_checkpoints": improved, "full_profile_score": profiles, "early_stop": plateau_state,
        })
        print(f"{args.arm} | época {epoch}/{args.epochs} | actualización {step}/{steps} | "
              f"val PCE {pce:.6f} pp | val J–V MPP {jv:.6f} mA/cm²", flush=True)
        if early:
            stop_reason = "validation_plateau"
            print(f"{args.arm} | EARLY STOP: {plateau_state['stagnant_epochs']} epochs without "
                  f"a qualifying validation improvement, ending at epoch {epoch}/{args.epochs}", flush=True)
            break
    if not lean:
        from associations import summarize
        summarize(out)
    (out / "final.json").write_text(json.dumps({"epoch": epoch, "updates": step, "max_epochs": args.epochs,
                                                "reason": stop_reason, "best_scores": best}, indent=2) + "\n")
    (out / "DONE").write_text(f"{epoch} epochs / {step} optimizer updates / {stop_reason}\n", encoding="utf-8")
    print(f"VMP22 DONE {args.arm}", flush=True)


def storage_required(train_count, val_states, epochs, arms):
    # Upper bound for full float64 state arrays without crediting compression.
    return int((train_count * v18.K + val_states) * RAW_BYTES_PER_STATE * epochs * arms * 1.06)


@torch.no_grad()
def sample_storage(model, train, val, stats, directory, seed=0):
    """Measure the production HDF5 layout on actual full minibatch states."""
    model.eval()
    rng = torch.Generator(device=train.x.device).manual_seed(seed)
    ids = torch.randperm(train.B.D, device=train.x.device, generator=rng)[:BATCH]
    d, k = v5.window_states(train, ids)
    sizes = {}
    for name, data, device, bias in (
        ("train", train, d, k),
        ("validation", val, *val.B.VM.nonzero(as_tuple=True)),
    ):
        device, bias = device[:len(d)], bias[:len(d)]
        with tempfile.TemporaryFile(dir=directory) as tmp:
            with h5py.File(tmp, "w") as f:
                for i, (di, vi) in enumerate(zip(device.split(96), bias.split(96), strict=True)):
                    state = v20.BASE_STATE(model, data, di, data.B.V[di, vi], stats)
                    observe(data, di, vi, state, Totals(), f.create_group(f"states_{i:03d}"))
            sizes[name] = {"sample_states": len(device), "compressed_bytes": tmp.seek(0, 2)}
    sizes["estimate_1000_epochs_one_arm_bytes"] = int(
        1000 * (train.B.D * v18.K * sizes["train"]["compressed_bytes"] / sizes["train"]["sample_states"]
                + int(np.sum(val.count)) * sizes["validation"]["compressed_bytes"] / sizes["validation"]["sample_states"])
    )
    return sizes


def check_lean_validation(model, val, stats):
    metrics, seconds = {}, {}
    for mode in ("full", "lean"):
        torch.cuda.synchronize()
        start = time.monotonic()
        metrics[mode] = validate(model, val, stats, lean=mode == "lean")
        torch.cuda.synchronize()
        seconds[mode] = time.monotonic() - start
    profile_keys = [k for k in metrics["full"]["full"] if "_RMSE_" in k]
    if len(profile_keys) != 5:
        raise ValueError("Expected five full-profile RMSE keys")
    keys = [("full", k) for k in profile_keys] + [("mpp", k) for k in (
        "head_window_pce_error_pp", "vmp_head_error_mV", "JV_MAE_mAcm2")]
    for scope, key in keys:
        full, lean = (metrics[mode][scope][key] for mode in ("full", "lean"))
        if full != lean:
            raise ValueError(f"Full/lean mismatch for {scope}.{key}: {full!r} != {lean!r}")
    print(f"LEAN VALIDATION PARITY full={seconds['full']:.3f}s lean={seconds['lean']:.3f}s | "
          + ", ".join(f"{scope}.{key}" for scope, key in keys), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="all")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", choices=("full", "compact"), default="full")
    parser.add_argument("--lean-report", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--measure-storage", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or (not args.preflight_only and args.epochs != 1000):
        parser.error("the campaign requires 1000 epochs")
    if args.lean_report and args.archive != "compact":
        parser.error("--lean-report requires --archive compact")
    if not torch.cuda.is_available():
        parser.error("the workstation CUDA device is required")
    if args.resume:
        if not args.lean_report or args.preflight_only:
            parser.error("--resume requires a compact lean training run")
        if (args.out / "DONE").exists() or not (args.out / "last.pt").is_file():
            parser.error("--resume requires a nonterminal output with last.pt")
    elif args.out.exists():
        parser.error(f"output already exists: {args.out}")
    if args.measure_storage is not None and not args.preflight_only:
        parser.error("--measure-storage is only for --preflight-only")
    torch.manual_seed(args.seed)
    root = v10.fixed_root()
    train, _, specs = v18.load_data(root, "train", 1566)
    val, materials, _ = v18.load_data(root, "val", 195, specs)
    if set(train.B.uids) & set(val.B.uids):
        raise ValueError("train and validation UIDs overlap")
    model, stats, source_val, source = v20.load_joint(train)
    if args.resume:
        checks = json.loads((args.out / "config.json").read_text())["preflight"]
    else:
        with (patch.multiple(v20, BATCH=BATCH, PHYS_DEV=PHYS_DEV),
              patch.multiple(v10, DATA=DATA, terms8=v20.terms20), patch.object(v11, "DATA", DATA)):
            checks, _, _ = v20.preflight(model, train, val, stats, materials, source_val, print)
    needed = storage_required(train.B.D, int(np.sum(val.count)), args.epochs, 1)
    print(f"Full history upper estimate per arm: {needed / 1e9:.1f} GB", flush=True)
    if args.preflight_only:
        if args.lean_report:
            check_lean_validation(model, val, stats)
        if args.measure_storage is not None:
            print("ARCHIVE SAMPLE " + json.dumps(sample_storage(model, train, val, stats, args.measure_storage, args.seed)),
                  flush=True)
        print("VMP22 PREFLIGHT PASS", flush=True)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.out.parent).free
    minimum = needed + 2_000_000_000 if args.archive == "full" else 1_000_000_000
    if free < minimum:
        raise RuntimeError(f"{args.archive} archive needs {minimum} bytes, {free} bytes available in {args.out.parent}")
    if not args.resume:
        args.out.mkdir(exist_ok=False)
    run_arm(args, train, val, model, stats, source, checks, args.out)


if __name__ == "__main__":
    main()
