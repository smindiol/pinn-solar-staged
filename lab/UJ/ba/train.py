"""Train the UJ current-only ablation on the frozen R0 cache splits."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
sys.path.insert(0, os.environ.get("STAGED_SRC") or str(PROJECT / "implementations/pinn-solar-staged/src"))

from Staged_PINN_Solar import pce, weights
from Staged_PINN_Solar.scaling import Scales
from ujnet import UJNet, features, resolved_mask, data_loss, data_terms, continuity_loss, terminal_A_cm2

METRICS = ("pce", "voc", "jsc", "ff")
CACHE_ROOT = Path.home() / "smindiola/runs/results/UJ_r0"
CACHE_KEYS = ("uid", "material", "n_V", "V", "J_term", "x", "delta", "Gbar", "Jgen",
              "Jn_face", "Jp_face", "RG", "junction_s")
J0 = Scales().J0


class Split:
    def __init__(self, args, name, stats=None):
        label = {"train": 0, "val": 1, "test": 2}[name]
        with h5py.File(args.data, "r") as source:
            ids = np.flatnonzero(source["split"][:] == label)
            uids = source["uid"][ids].astype(str)
            self.p_in = float(source.attrs["P_in"])
            self.stored_pce = source["dev/pce"][ids[:4] if args.smoke else ids]
            raw = source["xi_hat"][ids[:4] if args.smoke else ids]
            specs = source.attrs["specs"]

        with np.load(getattr(args, f"cache_{name}")) as archive:
            cache_uids = archive["uid"].astype(str)
            positions = {uid: index for index, uid in enumerate(cache_uids)}
            if len(positions) != len(cache_uids) or set(positions) != set(uids):
                raise ValueError(f"{name} cache differs from the frozen HDF5 split")
            selected = uids[:4] if args.smoke else uids
            order = [positions[uid] for uid in selected]
            keys = CACHE_KEYS
            if name == "test" or (name == "val" and args.smoke):
                keys = tuple(key for key in keys if key not in ("Jn_face", "Jp_face", "RG"))
            elif name == "val":
                keys += ("n", "p", "Ndop")
            self.cache = {key: archive[key][order] for key in keys}
        self.cache.update(xi_hat=raw, specs=specs)
        self.uid = selected
        self.x, self.stats = features(self.cache, stats)
        self.count = self.cache["n_V"]
        self.valid = np.arange(self.cache["V"].shape[1]) < self.count[:, None]
        if ((self.count < 3) | (self.count > self.valid.shape[1])).any():
            raise ValueError(f"{name} contains an invalid voltage count")
        self.target = self.summarize(self.cache["J_term"])
        if not np.allclose(self.target[:, 0], self.stored_pce, atol=1e-8, rtol=0):
            raise ValueError(f"{name} cache J–V curves do not reproduce the frozen PCE labels")
        self.faces = (self.cache["x"][:, :-1] + self.cache["x"][:, 1:]) / 2

    def summarize(self, curves):
        return np.array([
            [summary[key] for key in METRICS]
            for summary in (
                pce.jv_summary(v[:count], j[:count], self.p_in)
                for v, j, count in zip(self.cache["V"], curves, self.count)
            )
        ])

    def check_terminal_units(self):
        cache = self.cache
        total = (cache["Jn_face"] + cache["Jp_face"]).mean(axis=-1)
        terminal = terminal_A_cm2(
            torch.as_tensor(total / cache["Jgen"][:, None]),
            {"Jgen": torch.as_tensor(cache["Jgen"][:, None]), "J0": J0},
        ).detach().cpu().numpy()
        scale = np.max(np.where(self.valid, np.abs(cache["J_term"]), 0), axis=1)
        error = np.where(self.valid, np.abs(terminal - cache["J_term"]), 0)
        discrepancy = float(np.max(error / np.maximum(scale[:, None], 1e-12)))
        if not discrepancy < 1e-4:
            raise ValueError(f"Stored J failed the R0 terminal conversion check ({discrepancy:.3e})")
        return discrepancy


def tensor(values, args, dtype=torch.float64):
    return torch.as_tensor(values, dtype=dtype, device=args.device)


def forward(model, split, devices, voltages, coordinates, args):
    """Coordinates [Q, P], with Q real device/voltage pairs and P faces."""
    q, points = coordinates.shape
    dtype = next(model.parameters()).dtype
    x = tensor(split.x[devices], args, dtype)
    v = tensor(split.cache["V"][devices, voltages] / args.v_max, args, dtype)
    outputs = model(tensor(coordinates, args, dtype).reshape(-1),
                    x.repeat_interleave(points, dim=0),
                    v.repeat_interleave(points))
    return tuple(output.reshape(q, points).double() for output in outputs)


def batch_terms(model, split, devices, voltages, cells, args):
    """UJNet batch ABI: Q valid sweeps, C cells, two faces (left/right) per cell."""
    device = devices[:, None, None]
    voltage = voltages[:, None, None]
    faces = cells[..., None] + np.arange(2)
    coordinates = split.faces[device, faces]
    cache = split.cache
    t, jn, jp = forward(model, split, devices, voltages,
                        coordinates.reshape(len(devices), -1), args)
    jn, jp = jn.reshape(faces.shape), jp.reshape(faces.shape)
    ds = coordinates[..., 1] - coordinates[..., 0]
    batch = {
        "Jn_face": tensor(cache["Jn_face"][device, voltage, faces], args),
        "Jp_face": tensor(cache["Jp_face"][device, voltage, faces], args),
        "J_term": tensor(cache["J_term"][devices, voltages], args),
        "Jgen": tensor(cache["Jgen"][devices], args),
        "Gbar": tensor(cache["Gbar"][devices], args),
        "RG": tensor(cache["RG"][devices[:, None], voltages[:, None], cells + 1], args),
        "ds": tensor(ds, args),
        "resolved": tensor(np.ones_like(cells, dtype=bool), args, torch.bool),
        "J0": J0,
    }
    parts = data_terms(t[:, 0], jn, jp, batch)
    terms = {key: parts[key] for key in args.data_terms}
    if args.arm == "B":
        terms["cont"] = continuity_loss(jn, jp, batch)
    return terms


def sample_cells(mask, devices, voltages, count, rng):
    picked = []
    for device, voltage in zip(devices, voltages):
        available = np.flatnonzero(mask[device, voltage])
        if available.size == 0:
            raise ValueError(f"No resolved cells for device {device}, voltage {voltage}")
        picked.append(rng.choice(available, count, replace=available.size < count))
    return np.stack(picked)


def errors_and_metrics(split, predictions, v_max):
    actual = split.target
    residual = predictions - actual
    # Keep missing crossings visible and prevent them improving the selection score.
    penalty = np.array([1., v_max, 1000., 1.])
    scored = np.where(np.isfinite(actual), np.where(np.isfinite(residual), residual, penalty), np.nan)
    crossing = np.isfinite(predictions[:, 1])

    def summarize(rows):
        metrics = {}
        for k, name in enumerate(METRICS):
            keep = rows & np.isfinite(scored[:, k])
            err = scored[keep, k]
            ref = actual[keep, k]
            signed = residual[rows & np.isfinite(residual[:, k]), k]
            tss = np.square(ref - ref.mean()).sum() if ref.size else 0
            metrics[name] = {
                "mae": float(np.abs(err).mean()) if err.size else None,
                "median_abs_error": float(np.median(np.abs(err))) if err.size else None,
                "rmse": float(np.sqrt(np.square(err).mean())) if err.size else None,
                "r2": float(1 - np.square(err).sum() / tss) if tss > 0 else None,
                "signed_mean": float(signed.mean()) if signed.size else None,
                "n_reference_defined": int(keep.sum()),
                "n_prediction_defined": int(signed.size),
            }
        return metrics

    return {
        **summarize(np.ones(len(actual), dtype=bool)),
        "with_crossing_only": summarize(crossing & np.isfinite(actual[:, 1])),
        "n_no_crossing": int((~crossing).sum()),
        "abs_error_by_uid": {
            str(uid): [float(abs(e)) if np.isfinite(e) else None for e in row]
            for uid, row in zip(split.uid, scored)
        },
    }


@torch.no_grad()
def evaluate(model, split, args):
    curves = np.full_like(split.cache["V"], np.nan)
    devices, voltages = np.nonzero(split.valid)
    t, _, _ = forward(model, split, devices, voltages, np.zeros((len(devices), 1)), args)
    batch = {"Jgen": tensor(split.cache["Jgen"][devices], args), "J0": J0}
    terminal = terminal_A_cm2(t[:, 0], batch).cpu().numpy()
    if not np.isfinite(terminal).all():
        raise FloatingPointError("Nonfinite terminal prediction")
    curves[devices, voltages] = terminal
    report = errors_and_metrics(split, split.summarize(curves), args.v_max)
    near = []
    for i, voc in enumerate(split.target[:, 1]):
        if np.isfinite(voc):
            count = split.count[i]
            hi = min(np.searchsorted(split.cache["V"][i, :count], voc), count - 1)
            window = slice(max(0, hi - 1), hi + 1)
            near.extend(np.abs(curves[i, window] - split.cache["J_term"][i, window]) * 1e4)
    report["near_voc_current_mae_mA_cm2"] = float(np.mean(near)) if near else None
    return report


@torch.no_grad()
def diagnostics(model, split, args):
    cache = split.cache
    resolved = resolved_mask(cache)
    values = {key: [] for key in ("contact", "depletion", "bulk")}
    total, flatness = 0, 0.
    for device, count in enumerate(split.count):
        coordinates = np.broadcast_to(split.faces[device], (count, split.faces.shape[1]))
        t, jn, jp = forward(model, split, np.full(count, device), np.arange(count), coordinates, args)
        flatness = max(flatness, float((jn + jp - t[:, :1]).abs().max()))
        ds = np.diff(split.faces[device])
        source = ds * cache["RG"][device, :count, 1:-1] / cache["Gbar"][device]
        residuals = np.stack((np.diff(jn.cpu(), axis=-1) - source,
                              np.diff(jp.cpu(), axis=-1) + source), axis=-1)
        contact = (cache["x"][device, 1:-1] <= .05) | (cache["x"][device, 1:-1] >= .95)
        depletion = np.abs(cache["n"][device, :count, 1:-1] -
                           cache["p"][device, :count, 1:-1]) < .1 * np.abs(cache["Ndop"][device, 1:-1])
        # Region conventions match R0 checks.py. Report every real cell, including high-floor cells.
        regions = np.broadcast_arrays(contact, ~contact & depletion, ~contact & ~depletion)
        for key, region in zip(values, regions):
            values[key].append(np.abs(residuals[region]))
        total += source.size
    result = {}
    for key, pieces in values.items():
        rows = np.concatenate(pieces)
        result[key] = {carrier: {"median": float(np.median(column)), "p95": float(np.quantile(column, .95))}
                       if column.size else None for carrier, column in zip(("n", "p"), rows.T)}
    return {"cell_residual": result, "flatness_max": flatness,
            "resolved_fraction": float(np.count_nonzero(resolved & split.valid[..., None]) / total)}


def fit(args):
    started = time.perf_counter()
    train = Split(args, "train")
    val = Split(args, "val", train.stats)
    args.v_max = float(np.max(train.cache["V"][train.valid]))
    scale = np.array([column[np.isfinite(column)].std() if np.isfinite(column).any() else 0.
                      for column in train.target.T])
    if not args.smoke and np.any(scale <= 0):
        raise ValueError("Every metric needs a positive train standard deviation")
    scale = np.where(scale > 0, scale, 1.)
    terminal_check = train.check_terminal_units()
    resolved = resolved_mask(train.cache)
    coverage = float(np.count_nonzero(resolved & train.valid[..., None]) /
                     (train.valid.sum() * resolved.shape[-1]))
    print(f"train resolved coverage={coverage:.6f} terminal conversion error={terminal_check:.3e}", flush=True)

    torch.manual_seed(args.seed)
    model = UJNet(train.x.shape[1]).to(device=args.device, dtype=getattr(torch, args.dtype))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    per_epoch = math.ceil(len(train.uid) / args.batch)
    steps = args.steps or (20 if args.smoke else args.epochs * per_epoch)
    # An explicit --steps (user request 2026-11-18: 1000 stochastic mini-batch steps) overrides the epoch budget.
    if not args.smoke and args.steps is None and steps < args.epochs * per_epoch:
        raise ValueError("--steps must cover all requested full training epochs")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=5e-6)
    best_score, best_step = math.inf, None
    term_names = list(args.data_terms) + (["cont"] if args.arm == "B" else [])
    # recalib == 0: legacy rule (one balance at step 0, cont vs the summed data term).
    # recalib > 0: every term balanced against the jn term every `recalib` steps (gradient-norm ratio).
    lambdas = {name: (0. if name == "cont" else 1.) for name in term_names}
    lambda_log = []
    loop_started = time.perf_counter()
    with (args.out / "history.csv").open("w", newline="") as stream:
        history = csv.writer(stream)
        history.writerow(["step", "data_loss", "continuity_loss", "lambda_c", "lr", "val_score",
                          "loss_jn", "loss_jp", "loss_T", "lambda_jp", "lambda_T"])
        for step in range(steps):
            epoch, batch_index = divmod(step, per_epoch)
            if batch_index == 0:
                order = np.random.default_rng([args.seed, epoch, 0]).permutation(len(train.uid))
            ids = order[batch_index * args.batch:(batch_index + 1) * args.batch]
            local, voltages = np.nonzero(train.valid[ids])
            devices = ids[local]
            rng = np.random.default_rng([args.seed, step, 1])
            cells = sample_cells(resolved, devices, voltages, args.cells, rng)
            optimizer.zero_grad(set_to_none=True)
            values = {name: 0. for name in term_names}
            gradients = None
            if args.recalib > 0:
                recal = step % args.recalib == 0 and len(term_names) > 1
            else:
                recal = step == 0 and "cont" in term_names
            # Accumulate exact batch means in chunks of sweep rows to bound activation memory.
            for start in range(0, len(devices), 128):
                sl = slice(start, start + 128)
                fraction = len(devices[sl]) / len(devices)
                terms = batch_terms(model, train, devices[sl], voltages[sl], cells[sl], args)
                for name in term_names:
                    values[name] += fraction * terms[name].item()
                if recal:
                    if args.recalib > 0:
                        groups = {name: fraction * terms[name] for name in term_names}
                    else:
                        groups = {"data": fraction * sum(terms[n] for n in args.data_terms),
                                  "cont": fraction * terms["cont"]}
                    chunk = weights.term_gradients(groups, model.parameters())
                    if gradients is None:
                        gradients = chunk
                    else:
                        for key in gradients:
                            gradients[key] += chunk[key]
                else:
                    loss = sum(lambdas[name] * terms[name] for name in term_names)
                    (fraction * loss).backward()

            if gradients is not None:
                norms = {key: np.linalg.norm(g.astype(np.float64)) for key, g in gradients.items()}
                reference = "jn" if args.recalib > 0 else "data"
                if not all(np.isfinite(v) and v > 0 for v in norms.values()):
                    raise FloatingPointError(f"Cannot balance gradient norms at step {step}: {norms}")
                if args.recalib > 0:
                    for name in term_names:
                        lambdas[name] = float(norms[reference] / norms[name])
                    flat = sum(lambdas[name] * gradients[name] for name in term_names)
                else:
                    lambdas["cont"] = float(norms["data"] / norms["cont"])
                    flat = gradients["data"] + lambdas["cont"] * gradients["cont"]
                lambda_log.append([step] + [lambdas[name] for name in term_names])
                offset = 0
                for param in model.parameters():
                    end = offset + param.numel()
                    param.grad = tensor(flat[offset:end], args, param.dtype).reshape_as(param)
                    offset = end
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()

            completed = step + 1
            score = None
            if completed % 100 == 0 or completed == steps:
                model.eval()
                report = evaluate(model, val, args)
                model.train()
                maes = [report[key]["mae"] for key in METRICS]
                score = math.inf if None in maes else sum(mae / std for mae, std in zip(maes, scale))
                if score < best_score:
                    best_score, best_step = score, completed
                    torch.save({"model": model.state_dict(), "stats": train.stats, "v_max": args.v_max,
                                "n_in": train.x.shape[1], "dtype": args.dtype,
                                "arm": args.arm, "seed": args.seed, "smoke": args.smoke}, args.out / "best.pt")
            data_value = sum(values[n] for n in args.data_terms)
            cont_value = values.get("cont", 0.)
            lambda_c = lambdas.get("cont", 0.)
            history.writerow([completed, data_value, cont_value, lambda_c, lr, score,
                              values.get("jn"), values.get("jp"), values.get("T"),
                              lambdas.get("jp"), lambdas.get("T")])
            if completed == 1 or completed % args.log_every == 0 or score is not None:
                stream.flush()
                lam = " ".join(f"{k}={v:.4g}" for k, v in lambdas.items())
                print(f"{args.arm}/{args.seed} step {completed}/{steps} data={data_value:.5g} "
                      f"cont={cont_value:.5g} lambda={lambda_c:.5g} [{lam}] val={score}", flush=True)

    loop_seconds = time.perf_counter() - loop_started
    checkpoint = torch.load(args.out / "best.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    report = evaluate(model, val, args)
    if not args.smoke:
        report["physics"] = diagnostics(model, val, args)
    elapsed = time.perf_counter() - started
    result = {"arm": args.arm, "seed": args.seed, "dtype": args.dtype, "smoke": args.smoke,
              "best_step": best_step, "best_val_score": best_score, "lambda_c": lambdas.get("cont", 0.),
              "lambdas_final": lambdas, "lambda_history": lambda_log,
              "data_terms": list(args.data_terms), "recalib": args.recalib,
              "train_resolved_fraction": coverage, "terminal_conversion_max_relative_error": terminal_check,
              "steps": steps, "batch": args.batch, "cells": args.cells,
              "wall_seconds": elapsed, "training_loop_seconds": loop_seconds,
              "val": report}
    write_report(args, result)


def write_report(args, result):
    path = args.out / "metrics.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def final_test(args):
    result = json.loads((args.out / "metrics.json").read_text())
    if "test" in result:
        raise ValueError("Test metrics already exist for this checkpoint")
    checkpoint = torch.load(args.out / "best.pt", map_location=args.device, weights_only=False)
    if checkpoint["smoke"] or (checkpoint["arm"], checkpoint["seed"]) != (args.arm, args.seed):
        raise ValueError("Final evaluation requires the matching full-run checkpoint")
    args.v_max = checkpoint["v_max"]
    model = UJNet(checkpoint["n_in"]).to(device=args.device, dtype=getattr(torch, checkpoint["dtype"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    test = Split(args, "test", checkpoint["stats"])
    result["test"] = evaluate(model, test, args)
    write_report(args, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("B", "A"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--data-terms", type=lambda v: tuple(v.split(",")), default=("jn", "jp", "T"),
                        help="comma list from jn,jp,T (default: jn,jp,T = original data_loss)")
    parser.add_argument("--recalib", type=int, default=0,
                        help="0 = one cont/data balance at step 0 (original); N>0 = rebalance every term "
                             "against jn by gradient norms every N steps")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--cells", type=int, default=96)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=os.environ.get("DPV_BASE_M6") or
                        PROJECT / "dpv-dataset/base_m6/base_m6.h5")
    parser.add_argument("--cache-train", type=Path, default=CACHE_ROOT / "cache.npz")
    parser.add_argument("--cache-val", type=Path, default=CACHE_ROOT / "cache_val.npz")
    parser.add_argument("--cache-test", type=Path, default=CACHE_ROOT / "cache_test.npz")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--smoke", action="store_true")
    test_mode = parser.add_mutually_exclusive_group()
    test_mode.add_argument("--no-test", dest="final", action="store_false", default=True)
    test_mode.add_argument("--final", action="store_true",
                           help="Report test once using an existing validation-selected checkpoint")
    parser.set_defaults(final=False)
    args = parser.parse_args()
    if not set(args.data_terms) <= {"jn", "jp", "T"} or len(set(args.data_terms)) != len(args.data_terms):
        parser.error("--data-terms must be distinct names from jn,jp,T")
    if args.recalib > 0 and "jn" not in args.data_terms:
        parser.error("--recalib balances against the jn term, so jn must be a data term")
    if args.recalib < 0:
        parser.error("--recalib must be >= 0")
    if args.smoke and args.final:
        parser.error("--smoke and --final cannot be combined")
    if args.seed < 0 or min(args.epochs, args.batch, args.cells, args.log_every) < 1:
        parser.error("seed must be nonnegative and training counts must be positive")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.smoke:
        args.cells = min(args.cells, 2)
        args.steps = min(args.steps or 20, 20)
    elif not args.final and args.steps is None and args.epochs < 300:
        parser.error("full training requires at least 300 epochs")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.final:
        final_test(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
