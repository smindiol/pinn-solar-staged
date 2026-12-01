"""E12 (experiments v22): select the checkpoints by the v20 amendment rule and test E12 against E11 all and control.

Inputs are the per-checkpoint files written by eval_e11_ventana.py / eval_e12_ventana.py (<arm>_<ckpt>.json/.npz,
374 validation devices as one set). Selection per arm: lowest window PCE MAE, ties to the later epoch. Per-device
quantities: p95 of Poisson, of continuity (one residual: the electron term; the hole term is the same residual with
the opposite sign) and of transport n and p, and the window PCE error. Paired two-sided Wilcoxon over the devices.

Primary criterion: the per-device p95 of transport n and of transport p of E12 are lower than those of E11 all
(Wilcoxon p < 0.05 and negative median of E12 - E11 all, in both). Secondary reading: transport of E12 not worse
than E11 control. Also reported: E11's own criterion against control applied to E12.

Usage: e12_compare.py --e12 <E12 eval_ventana dir> --e11 <E11 eval_ventana dir> --out <dir> [--e12-arm all]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

CKPTS = ("ep100", "ep200", "ep300", "ep400", "last", "best_pce", "best_phys")
ALPHA = 0.05
# per-device keys of the npz files; continuity enters once
RESIDUALS = {"poisson": "p95dev_poisson", "continuity": "p95dev_continuidad_n",
             "transport_n_mV": "p95dev_transporte_n_mV", "transport_p_mV": "p95dev_transporte_p_mV"}
POOLED = {"poisson": "poisson", "continuity": "continuidad_n", "transport_n_mV": "transporte_n_mV",
          "transport_p_mV": "transporte_p_mV"}


def select(folder: Path, arm: str) -> dict:
    cands = []
    for ck in CKPTS:
        f = folder / f"{arm}_{ck}.json"
        if f.exists():
            s = json.loads(f.read_text())
            cands.append((s["set374"]["pce_w"]["MAE_pp"], -s["epoch"], ck, s))
    if not cands:
        raise FileNotFoundError(f"no {arm}_<ckpt>.json in {folder}")
    _, _, ck, s = min(cands, key=lambda c: (c[0], c[1]))
    npz = dict(np.load(folder / f"{arm}_{ck}.npz", allow_pickle=False))
    return {"arm": arm, "checkpoint": ck, "epoch": s["epoch"], "summary": s["set374"], "dev": npz,
            "candidates": {c[2]: {"epoch": -c[1], "pce_w_MAE_pp": c[0]} for c in cands}}


def per_device(sel: dict) -> dict:
    d = sel["dev"]
    out = {k: np.asarray(d[v], dtype=float) for k, v in RESIDUALS.items()}
    out["pce_w_error_pp"] = np.abs(d["pce_w_pred_pp"] - d["pce_w_true_pp"])
    return out


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    if np.allclose(diff, 0):
        p = 1.0
    else:
        p = float(wilcoxon(a, b, alternative="two-sided").pvalue)
    return {"median_diff": float(np.median(diff)), "p": p, "lower": int((a < b).sum()), "devices": int(len(a))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e12", type=Path, required=True)
    ap.add_argument("--e11", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--e12-arm", default="all", help="arm name of the E12 files (all)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sel = {"E12": select(args.e12, args.e12_arm), "E11_all": select(args.e11, "all"),
           "E11_control": select(args.e11, "control")}
    uid = sel["E12"]["dev"]["uid"]
    for name, s in sel.items():
        if not np.array_equal(s["dev"]["uid"], uid):
            raise ValueError(f"{name}: device order differs from E12")
    if len(uid) != 374:
        raise ValueError(f"expected the 374 validation devices, got {len(uid)}")
    dev = {name: per_device(s) for name, s in sel.items()}
    material = sel["E12"]["dev"]["material"]

    tests = {other: {k: paired(dev["E12"][k], dev[other][k]) for k in dev["E12"]}
             for other in ("E11_all", "E11_control")}
    by_material = {m: {name: {k: float(np.quantile(dev[name][k][material == m], .95))
                              for k in ("transport_n_mV", "transport_p_mV")} for name in dev}
                   for m in sorted(set(material.tolist()))}
    for m in by_material:
        for name in dev:
            by_material[m][name]["pce_w_MAE_pp"] = float(dev[name]["pce_w_error_pp"][material == m].mean())

    def improved(t):
        return t["p"] < ALPHA and t["median_diff"] < 0

    def not_worse(t):
        return t["p"] >= ALPHA or t["median_diff"] < 0

    tr = ("transport_n_mV", "transport_p_mV")
    primary = all(improved(tests["E11_all"][k]) for k in tr)
    vs_control = all(not_worse(tests["E11_control"][k]) for k in tr)
    secondary = ("double weight explains the whole transport gap" if primary and vs_control else
                 "double weight explains part of the transport gap" if primary else "not applicable: primary not met")
    pooled = {name: {k: s["summary"]["physics"][v]["p95"] for k, v in POOLED.items()} for name, s in sel.items()}
    for name, s in sel.items():
        pooled[name]["pce_w_MAE_pp"] = s["summary"]["pce_w"]["MAE_pp"]
        pooled[name]["within_1pct"] = s["summary"]["pce_w"]["within_1pct"]
    ratios = {"poisson_p95": pooled["E12"]["poisson"] / pooled["E11_control"]["poisson"],
              "continuity_p95": pooled["E12"]["continuity"] / pooled["E11_control"]["continuity"],
              "pce_w_MAE": pooled["E12"]["pce_w_MAE_pp"] / pooled["E11_control"]["pce_w_MAE_pp"]}
    e11_criterion = ratios["poisson_p95"] <= 0.5 and ratios["continuity_p95"] <= 0.5 and ratios["pce_w_MAE"] <= 1.10

    result = {"protocol": "experiments v22, E12", "devices": int(len(uid)), "alpha": ALPHA,
              "selected": {n: {"checkpoint": s["checkpoint"], "epoch": s["epoch"], "candidates": s["candidates"]}
                           for n, s in sel.items()},
              "pooled_p95": pooled, "paired_tests_E12_minus": tests, "by_material": by_material,
              "criterion": {"primary_met": primary, "transport_not_worse_than_control": vs_control,
                            "secondary_reading": secondary, "e11_criterion_vs_control": e11_criterion,
                            "e11_ratios_vs_control": ratios}}
    (args.out / "e12_comparison.json").write_text(json.dumps(result, indent=1) + "\n")

    lines = ["# E12 against E11 (experiments v22), 374 validation devices, MPP window", "",
             "| Arm | Checkpoint | PCE MAE window (pp) | p95 Poisson | p95 continuity | p95 transport n (mV) | "
             "p95 transport p (mV) | Within 1 % |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n, s in sel.items():
        q = pooled[n]
        lines.append(f"| {n} | {s['checkpoint']} (ep {s['epoch']}) | {q['pce_w_MAE_pp']:.5f} | {q['poisson']:.4g} | "
                     f"{q['continuity']:.4g} | {q['transport_n_mV']:.4g} | {q['transport_p_mV']:.4g} | {q['within_1pct']} |")
    lines += ["", "| Per-device quantity | Median E12 - E11 all | p | E12 lower | Median E12 - E11 control | p | E12 lower |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for k in dev["E12"]:
        a, c = tests["E11_all"][k], tests["E11_control"][k]
        lines.append(f"| {k} | {a['median_diff']:.4g} | {a['p']:.2g} | {a['lower']}/{a['devices']} | "
                     f"{c['median_diff']:.4g} | {c['p']:.2g} | {c['lower']}/{c['devices']} |")
    lines += ["", f"Primary criterion met: {primary}. Secondary reading: {secondary}. "
              f"E11 criterion against control applied to E12: {e11_criterion} "
              f"(Poisson {ratios['poisson_p95']:.3f}, continuity {ratios['continuity_p95']:.3f}, PCE {ratios['pce_w_MAE']:.3f})."]
    (args.out / "e12_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
