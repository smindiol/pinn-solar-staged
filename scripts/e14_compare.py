"""E14 (experiments v27): the verdict and the report tables, from eval_e14.py's files.

Inputs are <eval>/<arm>_seed<N>.npz (and .json) for arms all and control, 374 validation devices as one set, checkpoint
`last` (epoch 500). The statistical unit is the device.

Criterion (seeds 2 and 3 only; seed 1 was seen and never decides): per device, the absolute full-curve PCE error
averaged over the two seeds; paired two-sided Wilcoxon all vs control over the 374 devices with p < 0.05 and a
negative median of all - control; and the window PCE MAE of all, averaged over the two seeds, at most 1.10 times that
of control. While a criterion seed is missing the verdict is `pending` (the operator reviews seed 2 before seed 3).

Also reported: per arm and seed, full-curve PCE MAE, mean relative error, devices within 1 %, window PCE MAE and the
Jsc, Voc, FF and Vmp MAE, with mean and sd over seeds 2-3 and 1-3; the paired comparisons of the protocol's second
table on seed-averaged values; and the sign-error table (curves per band, crossings, errors removed by dPV's R).
Writes e14_comparison.json, e14_comparison.md and figures/e14_curva_completa.png.

Usage: e14_compare.py --eval <eval_e14 output dir> --out <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from Staged_PINN_Solar import e14

_spec = importlib.util.spec_from_file_location("e12_compare", Path(__file__).resolve().parent / "e12_compare.py")
C12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C12)
paired, ALPHA = C12.paired, C12.ALPHA

ARMS = ("all", "control")
CRITERION_SEEDS = (2, 3)
ALL_SEEDS = (1, 2, 3)
DEVICES = 374
PCE_RATIO_MAX = 1.10
# the protocol's paired-comparison table: per-device quantities, compared on their seed averages
PAIRED = {"pce_full_error_pp": e14.pce_abs_error, "pce_window_error_pp": e14.window_abs_error,
          "p95_poisson": lambda d: np.asarray(d["p95dev_poisson"], dtype=float),
          "p95_continuity": lambda d: np.asarray(d["p95dev_continuidad_n"], dtype=float),
          "p95_transport_n_mV": lambda d: np.asarray(d["p95dev_transporte_n_mV"], dtype=float),
          "p95_transport_p_mV": lambda d: np.asarray(d["p95dev_transporte_p_mV"], dtype=float)}
ROW = ("pce_MAE_pp", "pce_rel_mean_pct", "within_1pct", "pce_w_MAE_pp", "jsc_MAE_mAcm2", "voc_MAE_mV", "ff_MAE_pp",
       "vmp_MAE_mV")


def load(folder: Path) -> dict:
    """{(arm, seed): {"dev": npz arrays, "meta": json}} for every evaluated arm and seed, device order checked."""
    runs = {}
    for arm in ARMS:
        for f in sorted(folder.glob(f"{arm}_seed*.npz")):
            seed = int(f.stem.rsplit("seed", 1)[1])
            meta = json.loads(f.with_suffix(".json").read_text())
            if (meta["arm"], meta["seed"], meta["checkpoint"]) != (arm, seed, "last"):
                raise ValueError(f"{f}: its json says {meta['arm']} seed {meta['seed']} {meta['checkpoint']}")
            runs[(arm, seed)] = {"dev": dict(np.load(f, allow_pickle=False)), "meta": meta}
    if not runs:
        raise FileNotFoundError(f"no <arm>_seed<N>.npz in {folder}")
    uid = next(iter(runs.values()))["dev"]["uid"]
    if len(uid) != DEVICES:
        raise ValueError(f"expected the {DEVICES} validation devices, got {len(uid)}")
    for key, r in runs.items():
        if not np.array_equal(r["dev"]["uid"], uid):
            raise ValueError(f"{key}: device order differs")
    return runs


def group_stats(rows: dict, seeds) -> dict:
    """Mean and sd over `seeds` of every row metric, per arm; None when a seed of the group is missing."""
    out = {}
    for arm in ARMS:
        have = [rows[(arm, s)] for s in seeds if (arm, s) in rows]
        out[arm] = ({m: e14.mean_sd([r[m] for r in have]) for m in ROW} if len(have) == len(seeds) else None)
    return out


def criterion(runs: dict) -> dict:
    missing = [f"{a} seed {s}" for a in ARMS for s in CRITERION_SEEDS if (a, s) not in runs]
    if missing:
        return {"status": "pending", "missing": missing}
    avg = {a: {q: e14.seed_average([f(runs[(a, s)]["dev"]) for s in CRITERION_SEEDS]) for q, f in PAIRED.items()}
           for a in ARMS}
    tests = {q: paired(avg["all"][q], avg["control"][q]) for q in PAIRED}
    full = tests["pce_full_error_pp"]
    ratio = float(avg["all"]["pce_window_error_pp"].mean() / avg["control"]["pce_window_error_pp"].mean())
    wilcoxon_ok = full["p"] < ALPHA and full["median_diff"] < 0
    window_ok = ratio <= PCE_RATIO_MAX
    return {"status": "met" if wilcoxon_ok and window_ok else "not met", "seeds": list(CRITERION_SEEDS),
            "wilcoxon_full_curve_met": wilcoxon_ok, "window_ratio": ratio, "window_ratio_met": window_ok,
            "paired_all_minus_control": tests}


def compare(folder: Path) -> tuple[dict, dict]:
    runs = load(folder)
    rows = {k: e14.summary(r["dev"]) for k, r in runs.items()}
    result = {"protocol": "experiments v27, E14", "devices": DEVICES, "alpha": ALPHA, "checkpoint": "last",
              "runs": {f"{a}_seed{s}": {"run": r["meta"].get("run"), "epoch": r["meta"].get("epoch")}
                       for (a, s), r in sorted(runs.items())},
              "per_seed": {f"{a}_seed{s}": v for (a, s), v in sorted(rows.items())},
              "seeds_2_3": group_stats(rows, CRITERION_SEEDS), "seeds_1_3": group_stats(rows, ALL_SEEDS),
              "sign": {f"{a}_seed{s}": e14.sign_table(r["dev"]) for (a, s), r in sorted(runs.items())},
              "criterion": criterion(runs)}
    return result, runs


def _fmt(x, nd=4):
    return "" if x is None else (f"{x}" if isinstance(x, int) else f"{x:.{nd}g}")


def report(result: dict) -> str:
    lines = ["# E14 (experiments v27): full J-V curve without the Vmp oracle, 374 validation devices, last", "",
             "| Arm and seed | " + " | ".join(ROW) + " |", "| --- " * (len(ROW) + 1) + "|"]
    for key, r in result["per_seed"].items():
        lines.append(f"| {key} | " + " | ".join(_fmt(r[m]) for m in ROW) + " |")
    for label, g in (("seeds 2-3", result["seeds_2_3"]), ("seeds 1-3", result["seeds_1_3"])):
        for arm in ARMS:
            if g[arm] is None:
                lines.append(f"| {arm}, mean ± sd, {label} | " + " | ".join("pending" for _ in ROW) + " |")
            else:
                lines.append(f"| {arm}, mean ± sd, {label} | " + " | ".join(
                    f"{_fmt(g[arm][m]['mean'])} ± {_fmt(g[arm][m]['sd'])}" for m in ROW) + " |")
    c = result["criterion"]
    lines += ["", "| Paired on the 374, seeds 2-3 | Median all - control | Wilcoxon p | all lower |",
              "| --- | --- | --- | --- |"]
    if c["status"] == "pending":
        lines.append("| (pending: " + ", ".join(c["missing"]) + ") | | | |")
    else:
        for q, t in c["paired_all_minus_control"].items():
            lines.append(f"| {q} | {_fmt(t['median_diff'])} | {_fmt(t['p'], 2)} | {t['lower']}/{t['devices']} |")
    lines += ["", "| Arm and seed | Curves with sign error 0-0.15 V | in the window | next to Voc | "
              "Premature, absent or multiple crossing | Errors removed by dPV R, low V | Errors removed by dPV R, Voc |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for key, t in result["sign"].items():
        lines.append(f"| {key} | {t['curves_low']} | {t['curves_window']} | {t['curves_voc']} | "
                     f"{t['curves_crossing_any']} | {t['removed_by_dpv_r_low']} | {t['removed_by_dpv_r_voc']} |")
    if c["status"] == "pending":
        verdict = "Criterion pending: missing " + ", ".join(c["missing"]) + "."
    else:
        t = c["paired_all_minus_control"]["pce_full_error_pp"]
        verdict = (f"Criterion {c['status']}: full-curve Wilcoxon p = {t['p']:.2g}, median all - control = "
                   f"{t['median_diff']:.4g} pp; window PCE MAE ratio all/control = {c['window_ratio']:.3f} "
                   f"(limit {PCE_RATIO_MAX}).")
    return "\n".join(lines + ["", verdict]) + "\n"


def figure(runs: dict, path: Path, worst: int = 3) -> None:
    """Predicted vs true full-curve PCE, and the J-V curves of the devices with the largest error, per arm and seed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = sorted({s for _, s in runs})
    fig, ax = plt.subplots(len(seeds), 2 * len(ARMS), figsize=(16, 3.6 * len(seeds)), squeeze=False)
    for i, seed in enumerate(seeds):
        for j, arm in enumerate(ARMS):
            a, b = ax[i, 2 * j], ax[i, 2 * j + 1]
            if (arm, seed) not in runs:
                a.set_axis_off(); b.set_axis_off(); continue
            d = runs[(arm, seed)]["dev"]
            t, p = np.asarray(d["true_pce_pp"]), np.asarray(d["pred_pce_pp"])
            a.scatter(t, p, s=6)
            lim = [np.nanmin(t), np.nanmax(t)]
            a.plot(lim, lim, "k--", lw=0.8)
            a.set(xlabel="true PCE (%)", ylabel="predicted PCE (%)", title=f"{arm}, seed {seed}")
            for k in np.argsort(-np.nan_to_num(e14.pce_abs_error(d), nan=np.inf))[:worst]:
                n = int(d["count"][k]); v = d["volts"][k, :n]; jg = d["jgen_mAcm2"][k]
                line, = b.plot(v, d["curve_T"][k, :n] * jg, lw=1, label=str(d["uid"][k]).rsplit("/", 1)[-1])
                b.plot(v, d["curve_T_ref"][k, :n] * jg, "--", lw=1, color=line.get_color())
            b.axhline(0, color="k", lw=0.5)
            b.set(xlabel="V (V)", ylabel="J (mA/cm²)", title=f"{arm}, seed {seed}: largest errors (dashed: dPV)")
            b.legend(fontsize=6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    result, runs = compare(args.eval)
    (args.out / "e14_comparison.json").write_text(json.dumps(result, indent=1) + "\n")
    text = report(result)
    (args.out / "e14_comparison.md").write_text(text)
    figure(runs, args.out / "figures" / "e14_curva_completa.png")
    print(text)


if __name__ == "__main__":
    main()
