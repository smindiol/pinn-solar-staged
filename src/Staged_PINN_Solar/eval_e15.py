"""E15 evaluation and verdict (experiments v32, E15): `last` of every training on the 374 validation devices.

  evaluate  one training: refuses a run whose history.json is not E15's arm and seed at the declared epochs or whose
            training did not finish; then, on the 195 val + 179 panel devices as ONE set, the full curve read
            without the Vmp oracle (terminal current at every stored voltage, cut where dPV would cut it, PCE and Vmp
            from calcPmax, Jsc = J(0), Voc linear between the last two points), the window PCE, the per-device p95 of
            the Eq. 48 residuals without tau on the window states, and the sign-error measures of `e15`. Writes
            <out>/<arm>_seed<N>.npz and .json; a training whose `last` is not finite is recorded without evaluation.
  verdict   the stability of every finished training of the given seeds (history.json and `last`), the four
            report tables and the criterion of `e15.criterion`. Writes <out>/e15_verdict.json and .md.

Usage (workstation, launched only through gpu_launch.sh with the operator's authorization):
  python -m Staged_PINN_Solar.eval_e15 evaluate --run <root>/<arm>/seed_<N> --arm <arm> --seed <N> --out <root>/eval
  python -m Staged_PINN_Solar.eval_e15 verdict --runs <root> --eval <root>/eval --out <root>/eval [--seeds 2 3]
Never reads the test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import e15

__provenance__ = {
    "revision": "experiments-protocolo-experimental-de-la-pinn-por-etapas-sobre-dpv-v32.md",
    "sections": ["E15"],
    "experiments": ["E15"],
    "invariants": [
        "evaluate_refuses_a_run_that_is_not_this_e15_training",
        "verdict_reads_stability_from_history_and_last",
        "verdict_refuses_a_different_device_order",
    ],
}

CURVES = ("T", "T_ref")


def check_run(folder: Path, arm: str, seed: int, epochs: int) -> dict:
    """The run's history config, refusing a run that is not E15's `arm` and `seed` trained for `epochs` epochs."""
    history = Path(folder) / "history.json"
    if not history.is_file():
        raise SystemExit(f"{history}: missing")
    if not (Path(folder) / "DONE").is_file():
        raise SystemExit(f"{folder}: training not finished (no DONE)")
    cfg = json.loads(history.read_text())["config"]
    got = (cfg.get("experiment"), cfg.get("arm"), cfg.get("seed"), cfg.get("epochs"))
    want = ("E15", arm, seed, epochs)
    if got != want:
        raise SystemExit(f"{history}: (experiment, arm, seed, epochs) = {got}, expected {want}")
    return cfg


def _pad_cat(arrays):
    width = max(a.shape[1] for a in arrays)
    return np.concatenate([np.pad(np.asarray(a, dtype=float), ((0, 0), (0, width - a.shape[1])),
                                  constant_values=np.nan) for a in arrays])


def _fit(a, width):
    a = np.asarray(a, dtype=float)
    return a[:, :width] if a.shape[1] >= width else np.pad(a, ((0, 0), (0, width - a.shape[1])),
                                                           constant_values=np.nan)


def evaluate(run: Path, arm: str, seed: int, out: Path, epochs: int = e15.EPOCHS, device: str = "cuda") -> dict:
    import torch

    from .evaluation import curves, evaluate_set, window_fom
    from .scaling import Scales
    from .state_decoder import DecoderScales
    from .state_network import StateNetwork
    from .train_r19 import load_sets

    cfg = check_run(run, arm, seed, epochs)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{arm}_seed{seed}"
    state = torch.load(Path(run) / "last.pt", map_location="cpu", weights_only=True)
    if int(state["epoch"]) != epochs:
        raise SystemExit(f"{run}/last.pt: epoch {state['epoch']}, E15 reads `last` at epoch {epochs}")
    meta = {"protocol": "experiments v32, E15", "arm": arm, "seed": seed, "checkpoint": "last",
            "epoch": int(state["epoch"]), "run": str(run), "commit_config": {k: cfg[k] for k in ("proposal", "lr")}}
    if not e15.params_finite(state["model"]):
        meta["finite"] = False
        (out / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"{name}: `last` is not finite; recorded without evaluation", flush=True)
        return meta
    train, cohorts, _ = load_sets("val374", device)
    st = DecoderScales(train)
    model = StateNetwork(train.x.shape[1]).to(device)
    del train
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    parts = []
    for data in cohorts:
        d, _ = evaluate_set(model, data, st)
        d.update(window_fom(model, data, st))
        parts.append((d, curves(model, data, st)))
    devd = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    missing = e15.missing_device_keys(devd)
    if missing:
        raise SystemExit(f"{name}: the evaluation lacks {missing}, which the E15 verdict reads")
    cur = {c: _pad_cat([p[1][c] for p in parts]) for c in CURVES}
    uids = [str(u) for data in cohorts for u in data.uids]
    volts = _fit(_pad_cat([data.volts for data in cohorts]), cur["T"].shape[1])
    count = np.concatenate([np.asarray(data.count, dtype=int) for data in cohorts])
    widx = np.concatenate([data.idx.cpu().numpy().astype(int) for data in cohorts])
    jgen = np.concatenate([data.jgen.double().cpu().numpy() * Scales().J0 * 1000 for data in cohorts])
    meas = e15.measures(cur["T"], cur["T_ref"], volts, count, widx)
    meta.update(finite=True, devices=len(uids), summary=e15.summary(devd), sign=e15.sign_table(meas))
    np.savez(out / f"{name}.npz", uid=np.asarray(uids), material=np.array([u.split("/")[0] for u in uids]),
             volts=volts, count=count, window_idx=widx, jgen_mAcm2=jgen, **devd, **meas,
             **{f"curve_{c}": cur[c] for c in CURVES})
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")
    s, g = meta["summary"], meta["sign"]
    print(f"{name}: {len(uids)} devices | full-curve PCE MAE {s['pce_MAE_pp']:.4f} pp | within 1 % "
          f"{s['within_1pct']} | window PCE MAE {s['pce_w_MAE_pp']:.5f} pp | curves with sign error "
          f"{g['curves_with_sign_error']}", flush=True)
    return meta


def load_trainings(runs: Path, seeds, epochs: int = e15.EPOCHS) -> dict:
    """{(arm, seed): {"stability", "finite"}} for every finished E15 training of `seeds` under `runs`."""
    import torch

    out = {}
    for arm in e15.ARMS:
        for seed in seeds:
            folder = Path(runs) / arm / f"seed_{seed}"
            if not (folder / "DONE").is_file():
                continue
            check_run(folder, arm, seed, epochs)
            history = json.loads((folder / "history.json").read_text())
            state = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
            out[(arm, seed)] = {"stability": e15.stability(history), "finite": e15.params_finite(state["model"])}
    return out


def load_evals(folder: Path, seeds) -> dict:
    """{(arm, seed): per-device arrays} of every evaluated training of `seeds`, the device order checked."""
    evals = {}
    for arm in e15.ARMS:
        for seed in seeds:
            f = Path(folder) / f"{arm}_seed{seed}.npz"
            if f.is_file():
                evals[(arm, seed)] = dict(np.load(f, allow_pickle=False))
    if evals:
        uid = next(iter(evals.values()))["uid"]
        if len(uid) != e15.DEVICES:
            raise ValueError(f"expected the {e15.DEVICES} validation devices, got {len(uid)}")
        for key, dev in evals.items():
            if not np.array_equal(dev["uid"], uid):
                raise ValueError(f"{key}: device order differs")
    return evals


def verdict(runs: Path, eval_dir: Path, out: Path, seeds=e15.CRITERION_SEEDS, epochs: int = e15.EPOCHS) -> dict:
    trainings = load_trainings(runs, seeds, epochs)
    evals = load_evals(eval_dir, seeds)
    rows = {k: e15.summary(v) for k, v in evals.items()}
    group = {}
    for arm in e15.ARMS:
        have = [rows[(arm, s)] for s in seeds if (arm, s) in rows]
        group[arm] = {m: e15.mean_sd([r[m] for r in have]) for m in e15.ROW} if len(have) == len(seeds) else None
    result = {"protocol": "experiments v32, E15", "devices": e15.DEVICES, "seeds": list(seeds), "epochs": epochs,
              "stability": {f"{a}_seed{s}": t for (a, s), t in sorted(trainings.items())},
              "per_seed": {f"{a}_seed{s}": r for (a, s), r in sorted(rows.items())},
              "seed_mean_sd": group,
              "sign": {f"{a}_seed{s}": e15.sign_table(v) for (a, s), v in sorted(evals.items())},
              "criterion": e15.criterion(trainings, evals, seeds)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "e15_verdict.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    text = e15.report(result)
    (out / "e15_verdict.md").write_text(text)
    print(text, flush=True)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("evaluate")
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--arm", choices=e15.ARMS, required=True)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--epochs", type=int, default=e15.EPOCHS)
    a.add_argument("--device", default="cuda")
    v = sub.add_parser("verdict")
    v.add_argument("--runs", type=Path, required=True)
    v.add_argument("--eval", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--seeds", type=int, nargs="+", default=list(e15.CRITERION_SEEDS))
    v.add_argument("--epochs", type=int, default=e15.EPOCHS)
    args = ap.parse_args(argv)
    if args.cmd == "evaluate":
        evaluate(args.run, args.arm, args.seed, args.out, args.epochs, args.device)
    else:
        verdict(args.runs, args.eval, args.out, tuple(args.seeds), args.epochs)


if __name__ == "__main__":
    main()
