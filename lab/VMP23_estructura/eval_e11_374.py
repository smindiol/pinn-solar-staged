"""Final evaluation of E11 checkpoints on the complete validation set (195 val + 179 panel = 374 devices).

One set, equal weight per device. For each checkpoint: MAE and MSE of every output on the MPP window (potentials in
mV, currents in mA/cm2), realistic physics residuals (median, p95, RMSE; per-device p95), terminal J-V curve over all
stored voltages (MAE, MSE in mA/cm2) and the J-V figures of merit (PCE, Pmax, Vmp, Voc, Jsc, FF). Writes
<out>/<arm>_<checkpoint>.json and .npz (per-device arrays) and, when both arms exist, Wilcoxon paired tests.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refina_fisica as RF  # noqa: E402

V2, pilot, v10, v13, v20, v3 = RF.V2, RF.pilot, RF.v10, RF.v13, RF.v20, RF.v3
from cpts import data_m  # noqa: E402

PANEL_ROOT = Path("/media/labdatos/DATOS/TDG/generalizacion_vmp22_20261125")
RUNS = Path("/media/labdatos/DATOS/TDG/E11_desde_cero")
CHANNELS = RF.CHANNELS
VTH_MV = 1000 * v3.VTH
FOM = ("pce_pp", "pmax_Wm2", "vmp_mV", "voc_mV", "jsc_mAcm2", "ff_pct")


def as_pilot_data(devs, device):
    data = v13.Data13(devs, device)
    d = torch.arange(data.B.D, device=device)
    data.d = d[:, None].expand_as(data.idx).flatten()
    data.k = data.idx.flatten()
    data.length = data.B.XD[:, -1:] - data.B.XD[:, :1]
    data.vmp_tensor = torch.as_tensor(data.vmp, device=device)
    data.reference = pilot.targets(data)
    return data


def load_panel(specs, exclude, device):
    devs = []
    for site, expected in (("local", 91), ("universidad", 88)):
        loaded, _ = v3.load_split(PANEL_ROOT / site, "generalizacion", specs)
        if len(loaded) != expected:
            raise ValueError(f"panel {site}: {len(loaded)} usable devices, expected {expected}")
        devs.extend(loaded)
    devs.sort(key=lambda item: item[0].uid)
    uids = {r.uid.rsplit("/", 1)[-1] for r, _, _ in devs}
    if len(devs) != 179 or len(uids) != 179 or uids & exclude:
        raise ValueError("panel must hold 179 unique devices disjoint from train and val")
    return as_pilot_data(devs, device)


def fom(volts, j_acm2, pin):
    r = v3.pce.jv_summary(volts, j_acm2, pin)
    return {"pce_pp": 100 * r["pce"], "pmax_Wm2": r["pmax"], "vmp_mV": 1000 * r["vmax"], "voc_mV": 1000 * r["voc"],
            "jsc_mAcm2": 0.1 * r["jsc"], "ff_pct": 100 * r["ff"]}


def evaluate_set(model, data, st):
    D = data.B.D
    out_abs = {c: [[] for _ in range(D)] for c in CHANNELS}
    phys = {}
    phys_dev = {}
    for r_ in torch.arange(len(data.d), device=data.d.device).split(RF.VAL_CHUNK):
        d, k = data.d[r_], data.k[r_]
        with torch.no_grad():
            _, pred, ref = RF.fields_and_refs(model, data, st, d, k)
            jg = data.jgen[d].double()[:, None]
            for c, a, b in zip(CHANNELS, pred, ref):
                e = ((a - b) * (jg * v3.J0 * 1000 if c.startswith("J") else VTH_MV)).abs().cpu().numpy()
                for row, dev in zip(e, d.cpu().numpy()):
                    out_abs[c][dev].append(row)
        for key, (rr, msk) in V2.continuous_scaled(model, data, st, d, k).items():
            if "robin" in key:
                continue
            a = rr.abs().cpu().numpy(); m = msk.cpu().numpy()
            phys.setdefault(key, []).append(a[m])
            for row, mrow, dev in zip(a, m, d.cpu().numpy()):
                phys_dev.setdefault(key, [[] for _ in range(D)])[dev].append(row[mrow])
    B = data.B
    d_all, k_all = B.VM.nonzero(as_tuple=True)
    pred = np.full(tuple(B.VM.shape), np.nan); ref = np.full_like(pred, np.nan)
    with torch.no_grad():
        for d, k in zip(d_all.split(96), k_all.split(96)):
            ctx = pilot.context(model, data, st, d, k)
            pred[d.cpu().numpy(), k.cpu().numpy()] = (ctx.T[:, 0] * data.jgen[d] * v3.J0).cpu().numpy()
            ref[d.cpu().numpy(), k.cpu().numpy()] = (
                (B.JN[d, k] + B.JP[d, k]).double().mean(1) * v3.J0).cpu().numpy()
    dev = {f"out_{c}_{s}": np.array([f(np.concatenate(out_abs[c][i])) for i in range(D)])
           for c in CHANNELS for s, f in (("mae", np.mean), ("mse", lambda x: np.mean(x ** 2)))}
    for key, rows in phys_dev.items():
        dev[f"p95dev_{key}"] = np.array([np.quantile(np.concatenate(r), .95) for r in rows])
    jv_err, fom_p, fom_t = [], {f: [] for f in FOM}, {f: [] for f in FOM}
    for i, count in enumerate(data.count):
        v = data.volts[i, :count]
        e = 1000 * (pred[i, :count] - ref[i, :count])  # mA/cm2
        jv_err.append(e)
        a, t = fom(v, pred[i, :count], data.p_in[i]), fom(v, ref[i, :count], data.p_in[i])
        for f in FOM:
            fom_p[f].append(a[f]); fom_t[f].append(t[f])
    dev["jv_mae"] = np.array([np.abs(e).mean() for e in jv_err])
    dev["jv_mse"] = np.array([(e ** 2).mean() for e in jv_err])
    for f in FOM:
        dev[f"pred_{f}"] = np.asarray(fom_p[f]); dev[f"true_{f}"] = np.asarray(fom_t[f])
    pooled = {"phys": {k_: np.concatenate(v) for k_, v in phys.items()},
              "out": {c: np.concatenate([np.concatenate(r) for r in out_abs[c]]) for c in CHANNELS},
              "jv": np.concatenate(jv_err)}
    return dev, pooled


def summarise(devs, pools):
    dev = {k: np.concatenate([d[k] for d in devs]) for k in devs[0]}
    phys = {k: np.concatenate([p["phys"][k] for p in pools]) for k in pools[0]["phys"]}
    out = {c: np.concatenate([p["out"][c] for p in pools]) for c in CHANNELS}
    jv = np.concatenate([p["jv"] for p in pools])
    s = {"devices": int(len(dev["jv_mae"]))}
    s["outputs"] = {c: {"unit": "mA/cm2" if c.startswith("J") else "mV",
                        "MAE": float(dev[f"out_{c}_mae"].mean()), "MSE": float(dev[f"out_{c}_mse"].mean()),
                        "MAE_pooled_points": float(out[c].mean()), "MSE_pooled_points": float((out[c] ** 2).mean())}
                    for c in CHANNELS}
    s["physics"] = {k: {"median": float(np.median(v)), "p95": float(np.quantile(v, .95)),
                        "rmse": float(np.sqrt(np.mean(v ** 2)))} for k, v in phys.items()}
    s["jv_curve"] = {"unit": "mA/cm2", "MAE": float(dev["jv_mae"].mean()), "MSE": float(dev["jv_mse"].mean()),
                     "MAE_pooled_points": float(np.abs(jv).mean()), "MSE_pooled_points": float((jv ** 2).mean())}
    fm = {}
    for f in FOM:
        e = dev[f"pred_{f}"] - dev[f"true_{f}"]
        fm[f] = {"MAE": float(np.nanmean(np.abs(e))), "MSE": float(np.nanmean(e ** 2)),
                 "p95_abs": float(np.nanquantile(np.abs(e), .95)), "max_abs": float(np.nanmax(np.abs(e)))}
    rel = 100 * np.abs(dev["pred_pce_pp"] - dev["true_pce_pp"]) / np.abs(dev["true_pce_pp"])
    fm["pce_rel_pct"] = {"mean": float(rel.mean()), "p95": float(np.quantile(rel, .95)), "max": float(rel.max()),
                         "within_1pct": int((rel <= 1).sum())}
    s["figures_of_merit"] = fm
    return s, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["all", "control"])
    ap.add_argument("--checkpoints", nargs="+", default=["best_pce", "last"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    root = v10.fixed_root()
    refs, rows = pilot.split_refs(root, "train")
    specs = data_m.xi_specs(rows)
    train = pilot.load_data(refs, specs, dev)
    st = v10.Stats8(train, torch.arange(train.B.D, device=dev))
    val = pilot.load_data(pilot.split_refs(root, "val")[0], specs, dev)
    seen = {u.rsplit("/", 1)[-1] for u in list(train.B.uids) + list(val.B.uids)}
    panel = load_panel(specs, seen, dev)
    uids = list(val.B.uids) + list(panel.B.uids)
    print(f"validation set: {val.B.D} + {panel.B.D} = {len(uids)} devices", flush=True)
    model = v20.JointPair(v13.Net13(train.x.shape[1])).to(dev)
    per_dev = {}
    for arm in args.arms:
        for ck in args.checkpoints:
            path = RUNS / arm / "seed_1" / f"{ck}.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"], strict=True); model.eval()
            res = [evaluate_set(model, data, st) for data in (val, panel)]
            s, d = summarise([r[0] for r in res], [r[1] for r in res])
            s.update({"arm": arm, "checkpoint": ck, "epoch": state["epoch"], "path": str(path)})
            (out / f"{arm}_{ck}.json").write_text(json.dumps(s, indent=1) + "\n")
            np.savez(out / f"{arm}_{ck}.npz", uid=np.asarray(uids), **d)
            per_dev[(arm, ck)] = d
            fm = s["figures_of_merit"]
            print(f"{arm} {ck} (epoch {state['epoch']}): PCE MAE {fm['pce_pp']['MAE']:.4f} pp | J-V MAE "
                  f"{s['jv_curve']['MAE']:.4f} mA/cm2 | Poisson p95 {s['physics']['poisson']['p95']:.3e} | "
                  f"continuity p95 {s['physics']['continuidad_n']['p95']:.3e}", flush=True)
    if {"all", "control"} <= set(args.arms):
        from scipy.stats import wilcoxon
        tests = {}
        for ck in args.checkpoints:
            a, c = per_dev[("all", ck)], per_dev[("control", ck)]
            rows_ = {"pce_abs_err_pp": (np.abs(a["pred_pce_pp"] - a["true_pce_pp"]), np.abs(c["pred_pce_pp"] - c["true_pce_pp"])),
                     "jv_mae": (a["jv_mae"], c["jv_mae"])}
            rows_.update({k: (a[k], c[k]) for k in a if k.startswith("p95dev_")})
            tests[ck] = {}
            for name, (x, y) in rows_.items():
                r = wilcoxon(x, y)
                tests[ck][name] = {"median_all_minus_control": float(np.median(x - y)), "W": float(r.statistic),
                                   "p_value": float(r.pvalue), "n": int(len(x))}
        (out / "wilcoxon.json").write_text(json.dumps(tests, indent=1) + "\n")
        print("wilcoxon: " + json.dumps(tests), flush=True)
    print("EVAL E11 374 DONE", flush=True)


if __name__ == "__main__":
    main()
