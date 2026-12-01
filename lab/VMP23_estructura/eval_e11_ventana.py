"""E11 amendment v20: re-evaluate the saved checkpoints of both arms on the MPP window only, without retraining.

Domain: the 9 MPP-window voltages of every device (the training states; window centred on the true Vmp = oracle
location, predicted J). The 374 validation devices (195 base_fixed val + 179 panel) are ONE set (protocol v21).
PCE in the window = max V.J over the window (v5.window_power, the VMP22 reader) / P_in, same
reader for predicted and stored J. Outputs and realistic residuals come from eval_e11_374.evaluate_set, which already
works on the window states. One process evaluates the --jobs it is given (arm:checkpoint) on --device; selection
(lowest window PCE MAE over the 374, ties to the later epoch) and the paired tests run afterwards on the saved files.
Writes <out>/<arm>_<ckpt>.{json,npz}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_e11_374 as E  # noqa: E402

pilot, v3, v10 = E.pilot, E.v3, E.v10
CKPTS = ["ep100", "ep200", "ep300", "ep400", "last", "best_pce", "best_phys"]
SUBSET = slice(None)  # the 374 validation devices, one set


def window_fom(model, data, st):
    B = data.B
    D = B.D
    T = np.zeros(tuple(data.idx.shape)); Tr = np.zeros_like(T)
    d_all, k_all = data.d, data.k
    with torch.no_grad():
        for r_ in torch.arange(len(d_all), device=d_all.device).split(96):
            d, k = d_all[r_], k_all[r_]
            ctx = pilot.context(model, data, st, d, k)
            j = r_.cpu().numpy()
            T.flat[j] = (ctx.T[:, 0] * data.jgen[d] * v3.J0).cpu().numpy()
            Tr.flat[j] = ((B.JN[d, k] + B.JP[d, k]).double().mean(1) * v3.J0).cpu().numpy()
    volts = (B.V[torch.arange(D, device=data.idx.device)[:, None], data.idx] * v3.VTH).cpu().numpy()
    p_in = np.asarray(data.p_in, dtype=float)
    pw, pce_p = pilot.v5.window_power(volts, T, p_in)
    tw, pce_t = pilot.v5.window_power(volts, Tr, p_in)
    vmp_p = volts[np.arange(D), (volts * T).argmax(1)]; vmp_t = volts[np.arange(D), (volts * Tr).argmax(1)]
    jv = 1000 * np.abs(T - Tr)
    return {"pce_w_pred_pp": 100 * pce_p, "pce_w_true_pp": 100 * pce_t, "vmp_w_pred_mV": 1000 * vmp_p,
            "vmp_w_true_mV": 1000 * vmp_t, "jv_w_mae": jv.mean(1)}


def summary(dev, pools, s):
    pce_e = np.abs(dev["pce_w_pred_pp"] - dev["pce_w_true_pp"])[s]
    rel = 100 * pce_e / np.abs(dev["pce_w_true_pp"][s])
    out = {"devices": int(len(pce_e)),
           "pce_w": {"MAE_pp": float(pce_e.mean()), "median_pp": float(np.median(pce_e)), "p95_pp": float(np.quantile(pce_e, .95)),
                     "max_pp": float(pce_e.max()), "rel_mean_pct": float(rel.mean()), "within_1pct": int((rel <= 1).sum())},
           "vmp_w_MAE_mV": float(np.abs(dev["vmp_w_pred_mV"] - dev["vmp_w_true_mV"])[s].mean()),
           "jv_w_MAE_mAcm2": float(dev["jv_w_mae"][s].mean()),
           "outputs_MAE": {c: float(dev[f"out_{c}_mae"][s].mean()) for c in E.CHANNELS}}
    phys = {k: np.concatenate([p["phys"][k] for p in pools]) for k in pools[0]["phys"]}
    out["physics"] = {k: {"median": float(np.median(v)), "p95": float(np.quantile(v, .95)), "rmse": float(np.sqrt(np.mean(v ** 2)))}
                      for k, v in phys.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", required=True, help="arm:checkpoint, e.g. all:ep100")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--mem-frac", type=float, default=0.35)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    torch.set_num_threads(args.threads)
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    root = v10.fixed_root()
    refs, rows = pilot.split_refs(root, "train")
    specs = E.data_m.xi_specs(rows)
    train = pilot.load_data(refs, specs, dev)
    st = v10.Stats8(train, torch.arange(train.B.D, device=dev))
    val = pilot.load_data(pilot.split_refs(root, "val")[0], specs, dev)
    seen = {u.rsplit("/", 1)[-1] for u in list(train.B.uids) + list(val.B.uids)}
    panel = E.load_panel(specs, seen, dev)
    del train
    uids = [str(u) for u in list(val.B.uids) + list(panel.B.uids)]
    material = np.array([u.split("/")[0] for u in uids])
    model = E.v20.JointPair(E.v13.Net13(val.x.shape[1])).to(dev)
    for job in args.jobs:
        arm, ck = job.split(":")
        if (out / f"{arm}_{ck}.json").exists():
            print(f"skip {job}: already done", flush=True); continue
        state = torch.load(E.RUNS / arm / "seed_1" / f"{ck}.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True); model.eval()
        parts = []
        for data in (val, panel):
            d, pool = E.evaluate_set(model, data, st)
            d = {k: v for k, v in d.items() if k.startswith(("out_", "p95dev_"))}
            d.update(window_fom(model, data, st))
            parts.append((d, pool))
        devd = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
        s = {"arm": arm, "checkpoint": ck, "epoch": int(state["epoch"]), "device": dev,
             "set374": summary(devd, [p[1] for p in parts], SUBSET)}
        np.savez(out / f"{arm}_{ck}.npz", uid=np.asarray(uids), material=material, **devd)
        (out / f"{arm}_{ck}.json").write_text(json.dumps(s, indent=1) + "\n")
        v = s["set374"]
        print(f"{arm} {ck} (ep {s['epoch']}, {dev}): 374 PCE_w MAE {v['pce_w']['MAE_pp']:.5f} pp | Poisson p95 "
              f"{v['physics']['poisson']['p95']:.3e} | continuity p95 {v['physics']['continuidad_n']['p95']:.3e}", flush=True)
    print("EVAL E11 VENTANA DONE", flush=True)


if __name__ == "__main__":
    main()
