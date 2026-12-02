"""E13 (experiments v24): select the checkpoints by the v20 amendment rule and test E13 against E12 all and E11 control.

Selection, per-device quantities and the paired two-sided Wilcoxon are e12_compare.py's own functions (loaded from
the file next to this one), so E13 is judged by the same bytes that judged E12.

Primary criterion: the per-device p95 of transport n and of transport p of E13 all are lower than those of E12 all
(Wilcoxon p < 0.05 and negative median of E13 all - E12 all, in both), and the window PCE MAE of E13 all is at most
1.10 times that of E12 all.
Secondary readings: the window PCE error of E13 control against E11 control; E11's criterion applied to E13 all
against E13 control (Poisson and continuity p95 at most half, window PCE MAE at most 1.10 times), with the transport
p95 of both; the lr reductions of each arm and whether an arm ended without any; the number of explosion epochs
(mean train loss above 10 times its previous minimum) of each E13 arm against its comparator, counted the same way.

Usage: e13_compare.py --e13 <E13 eval_ventana> --e12 <E12 eval_ventana> --e11 <E11 eval_ventana>
                      --e13-runs <E13 runs root> --e12-history <E12 all history.json>
                      --e11-control-history <E11 control history.json> --out <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("e12_compare", Path(__file__).resolve().parent / "e12_compare.py")
C12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C12)
select, per_device, paired, ALPHA, POOLED = C12.select, C12.per_device, C12.paired, C12.ALPHA, C12.POOLED

PCE_RATIO_MAX = 1.10
EXPLOSION = 10.0
TRANSPORT = ("transport_n_mV", "transport_p_mV")


def explosion_epochs(history: dict) -> list[int]:
    """Epochs whose mean train loss (train_terms["total"]) exceeds EXPLOSION times the smallest previous one
    (non-finite losses count as explosions and never enter the minimum)."""
    out, low = [], math.inf
    for e in history["epochs"]:
        if "train_terms" not in e:
            continue
        v = float(e["train_terms"]["total"])
        if not math.isfinite(v) or (math.isfinite(low) and v > EXPLOSION * low):
            out.append(int(e["epoch"]))
        if math.isfinite(v):
            low = min(low, v)
    return out


def curves(history: dict) -> dict:
    ep = [e for e in history["epochs"] if "train_terms" in e]
    return {"epoch": [e["epoch"] for e in ep], "lr": [e["lr"] for e in ep],
            "loss": [e["train_terms"]["total"] for e in ep]}


def figure(hist: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"E13_all": ("#1f6feb", "-"), "E12_all": ("#1f6feb", ":"),
             "E13_control": ("#6e7781", "-"), "E11_control": ("#6e7781", ":")}
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for name, h in hist.items():
        c = curves(h)
        color, ls = style[name]
        a.plot(c["epoch"], c["lr"], color=color, ls=ls, label=name)
        b.plot(c["epoch"], c["loss"], color=color, ls=ls, label=name)
    a.set_yscale("log"); b.set_yscale("log")
    a.set_ylabel("learning rate"); b.set_ylabel("mean train loss"); b.set_xlabel("epoch")
    a.legend(frameon=False, ncol=2); a.grid(alpha=.3); b.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    for name in ("--e13", "--e12", "--e11", "--e13-runs", "--e12-history", "--e11-control-history", "--out"):
        ap.add_argument(name, type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sel = {"E13_all": select(args.e13, "all"), "E13_control": select(args.e13, "control"),
           "E12_all": select(args.e12, "all"), "E11_control": select(args.e11, "control")}
    uid = sel["E13_all"]["dev"]["uid"]
    for name, s in sel.items():
        if not np.array_equal(s["dev"]["uid"], uid):
            raise ValueError(f"{name}: device order differs from E13 all")
    if len(uid) != 374:
        raise ValueError(f"expected the 374 validation devices, got {len(uid)}")
    dev = {name: per_device(s) for name, s in sel.items()}
    material = sel["E13_all"]["dev"]["material"]

    hist = {"E13_all": json.loads((args.e13_runs / "all" / "seed_1" / "history.json").read_text()),
            "E13_control": json.loads((args.e13_runs / "control" / "seed_1" / "history.json").read_text()),
            "E12_all": json.loads(args.e12_history.read_text()),
            "E11_control": json.loads(args.e11_control_history.read_text())}
    for name, h in hist.items():
        exp, arm = name.split("_")
        if h["config"].get("experiment") != exp or h["config"].get("arm") != arm:
            raise ValueError(f"{name}: history is {h['config'].get('experiment')!r} {h['config'].get('arm')!r}")

    tests = {"E13_all_minus_E12_all": {k: paired(dev["E13_all"][k], dev["E12_all"][k]) for k in dev["E13_all"]},
             "E13_control_minus_E11_control": {k: paired(dev["E13_control"][k], dev["E11_control"][k])
                                               for k in dev["E13_control"]}}
    pooled = {name: {k: s["summary"]["physics"][v]["p95"] for k, v in POOLED.items()} for name, s in sel.items()}
    for name, s in sel.items():
        pooled[name]["pce_w_MAE_pp"] = s["summary"]["pce_w"]["MAE_pp"]
        pooled[name]["within_1pct"] = s["summary"]["pce_w"]["within_1pct"]
    by_material = {m: {name: {**{k: float(np.quantile(dev[name][k][material == m], .95)) for k in TRANSPORT},
                              "pce_w_MAE_pp": float(dev[name]["pce_w_error_pp"][material == m].mean())}
                       for name in dev} for m in sorted(set(material.tolist()))}

    def improved(t):
        return t["p"] < ALPHA and t["median_diff"] < 0

    primary_t = tests["E13_all_minus_E12_all"]
    pce_ratio = pooled["E13_all"]["pce_w_MAE_pp"] / pooled["E12_all"]["pce_w_MAE_pp"]
    primary = all(improved(primary_t[k]) for k in TRANSPORT) and pce_ratio <= PCE_RATIO_MAX
    ratios = {"poisson_p95": pooled["E13_all"]["poisson"] / pooled["E13_control"]["poisson"],
              "continuity_p95": pooled["E13_all"]["continuity"] / pooled["E13_control"]["continuity"],
              "pce_w_MAE": pooled["E13_all"]["pce_w_MAE_pp"] / pooled["E13_control"]["pce_w_MAE_pp"]}
    e11_criterion = ratios["poisson_p95"] <= 0.5 and ratios["continuity_p95"] <= 0.5 and ratios["pce_w_MAE"] <= 1.10
    lr = {name: {"reductions": len(hist[name].get("lr_decisions", [])),
                 "decisions": hist[name].get("lr_decisions", []),
                 "never_reduced": not hist[name].get("lr_decisions")} for name in ("E13_all", "E13_control")}
    explosions = {name: explosion_epochs(h) for name, h in hist.items()}

    result = {"protocol": "experiments v24, E13", "devices": int(len(uid)), "alpha": ALPHA,
              "selected": {n: {"checkpoint": s["checkpoint"], "epoch": s["epoch"], "candidates": s["candidates"]}
                           for n, s in sel.items()},
              "pooled_p95": pooled, "paired_tests": tests, "by_material": by_material,
              "lr": lr, "explosion_epochs": explosions,
              "criterion": {"primary_met": primary, "pce_ratio_E13_all_over_E12_all": pce_ratio,
                            "control_pce_error_vs_E11_control": tests["E13_control_minus_E11_control"]["pce_w_error_pp"],
                            "e11_criterion_all_vs_control": e11_criterion, "e11_ratios_all_vs_control": ratios}}
    (args.out / "e13_comparison.json").write_text(json.dumps(result, indent=1) + "\n")
    figure(hist, args.out / "e13_lr.png")

    lines = ["# E13 against E12 all and E11 control (experiments v24), 374 validation devices, MPP window", "",
             "| Arm | Checkpoint | PCE MAE window (pp) | p95 Poisson | p95 continuity | p95 transport n (mV) | "
             "p95 transport p (mV) | Within 1 % | lr reductions | Explosion epochs |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n, s in sel.items():
        q = pooled[n]
        red = lr[n]["reductions"] if n in lr else "cosine"
        lines.append(f"| {n} | {s['checkpoint']} (ep {s['epoch']}) | {q['pce_w_MAE_pp']:.5f} | {q['poisson']:.4g} | "
                     f"{q['continuity']:.4g} | {q['transport_n_mV']:.4g} | {q['transport_p_mV']:.4g} | "
                     f"{q['within_1pct']} | {red} | {len(explosions[n])} |")
    lines += ["", "| Per-device quantity | Median E13 all - E12 all | p | E13 lower | Median E13 control - E11 control | "
              "p | E13 lower |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for k in dev["E13_all"]:
        a, c = tests["E13_all_minus_E12_all"][k], tests["E13_control_minus_E11_control"][k]
        lines.append(f"| {k} | {a['median_diff']:.4g} | {a['p']:.2g} | {a['lower']}/{a['devices']} | "
                     f"{c['median_diff']:.4g} | {c['p']:.2g} | {c['lower']}/{c['devices']} |")
    lines += ["", f"Primary criterion met: {primary} (PCE ratio E13 all / E12 all {pce_ratio:.3f}). "
              f"E11 criterion within E13 (all vs control): {e11_criterion} (Poisson {ratios['poisson_p95']:.3f}, "
              f"continuity {ratios['continuity_p95']:.3f}, PCE {ratios['pce_w_MAE']:.3f}). "
              f"Arms that never reduced the lr: {[n for n in lr if lr[n]['never_reduced']]}."]
    (args.out / "e13_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
