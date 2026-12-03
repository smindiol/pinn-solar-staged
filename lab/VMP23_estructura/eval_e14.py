"""E14 (experiments v27): full J-V curve evaluation of the `last` checkpoint (epoch 500), 374 validation devices.

For one arm and seed, on the 195 val + 179 panel devices as ONE set:
  - full curve without the Vmp oracle: eval_e11_374.evaluate_set (T predicted at every stored voltage, cut where dPV
    would cut it, PCE/Vmp from calcPmax, Jsc = J(0), Voc linear between the last two points; pce.jv_summary), plus
    the per-device p95 residuals and output errors on the window states it already computes;
  - window PCE (v20 reader): eval_e11_ventana.window_fom;
  - per-voltage terms T, T_ref, IG, IR_pred, IR_true with the quadrature of v6.t_phys (from TDG-v2
    analysis/nightlab/VMP23_estructura/diag_colapso.py) and the sign-error measures of Staged_PINN_Solar.e14.
Seed 1 is reused (E12 all, E11 control); seeds 2 and 3 are E14's own runs. The run's history.json must name the
script the arm trains with (E12 for all, E11 for control), the arm and the seed, or the job is refused.
Writes <out>/<arm>_seed<N>.json and .npz; a job whose json exists is skipped.

Usage: eval_e14.py --jobs all:1 control:1 --out <dir> [--device cuda] [--threads 8] [--mem-frac 0.35]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_e11_ventana as W  # noqa: E402

from Staged_PINN_Solar import e14  # noqa: E402

E = W.E
pilot, v3, v10 = E.pilot, E.v3, E.v10
dd = v3.dd

DATA = Path("/media/labdatos/DATOS/TDG")
SEED1_ROOT = {"all": DATA / "E12_una_continuidad", "control": DATA / "E11_desde_cero"}  # reused, never retrained
E14_ROOT = DATA / "E14_curva_completa"
EXPERIMENT = {"all": "E12", "control": "E11"}  # the training script each arm runs with
EPOCHS = 500
CURVES = ("T", "T_ref", "IG", "IR_pred", "IR_true")


def run_dir(arm: str, seed: int) -> Path:
    if arm not in EXPERIMENT:
        raise SystemExit(f"unknown arm {arm!r}; E14 has all and control")
    return (SEED1_ROOT[arm] if seed == 1 else E14_ROOT) / arm / f"seed_{seed}"


def check_run(folder: Path, arm: str, seed: int) -> dict:
    """Refuse a run whose own record does not say it is this arm and seed of the expected training script."""
    history = folder / "history.json"
    if not history.exists():
        raise SystemExit(f"{history}: missing")
    cfg = json.loads(history.read_text())["config"]
    got = (cfg.get("experiment"), cfg.get("arm"), cfg.get("seed"))
    if got != (EXPERIMENT[arm], arm, seed):
        raise SystemExit(f"{history}: (experiment, arm, seed) = {got}, expected {(EXPERIMENT[arm], arm, seed)}")
    return {k: cfg[k] for k in ("experiment", "arm", "seed", "data_scales") if k in cfg}


def to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def ave_dx(xd):
    dx = xd[:, 1:] - xd[:, :-1]
    return (dx[:, :-1] + dx[:, 1:]) / 2


def state_terms(model, data, st, d, k):
    """T, T_ref, IG, IR_pred and IR_true (all over Jgen) at the states (d, k), as diag_colapso.per_state."""
    B = data.B
    with torch.no_grad():
        ctx = pilot.context(model, data, st, d, k)
        m, XD, G = pilot.v6.cell(data, d)
        w = ave_dx(XD)
        jg = data.jgen[d]
        pot = [p.double() for p in ctx.pot]
        true = [B.POT[d, k, :, c].double() for c in range(3)]
        Rp = dd.recombination(m, dd.n_density(m, pot[0], pot[1]), dd.p_density(m, pot[0], pot[2]))
        Rt = dd.recombination(m, dd.n_density(m, true[0], true[1]), dd.p_density(m, true[0], true[2]))
        out = {"T": ctx.T[:, 0], "T_ref": (B.JN[d, k] + B.JP[d, k]).double().mean(1) / jg,
               "IG": (w * G[:, 1:-1]).sum(-1) / jg, "IR_pred": (w * Rp[:, 1:-1]).sum(-1) / jg,
               "IR_true": (w * Rt[:, 1:-1]).sum(-1) / jg}
    return {c: to_np(v.double()) for c, v in out.items()}


def curves(model, data, st) -> dict:
    """The per-voltage terms over every stored voltage, as [D, K] arrays (NaN outside the stored voltages)."""
    B = data.B
    out = {c: np.full(tuple(B.VM.shape), np.nan) for c in CURVES}
    d_all, k_all = B.VM.nonzero(as_tuple=True)
    for dc, kc in zip(d_all.split(96), k_all.split(96)):
        r = state_terms(model, data, st, dc, kc)
        di, ki = to_np(dc), to_np(kc)
        for c in CURVES:
            out[c][di, ki] = r[c]
    return out


def pad_cat(arrays):
    """Concatenate [D_i, K_i] arrays along devices, padding K with NaN."""
    width = max(a.shape[1] for a in arrays)
    return np.concatenate([np.pad(a.astype(float), ((0, 0), (0, width - a.shape[1])), constant_values=np.nan)
                           for a in arrays])


def fit(a, width):
    """Pad with NaN or cut the voltage columns to `width`; only the first count[i] entries are ever read."""
    a = np.asarray(a, dtype=float)
    if a.shape[1] >= width:
        return a[:, :width]
    return np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", required=True, help="arm:seed, e.g. all:1 control:1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--mem-frac", type=float, default=0.35)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    jobs = []
    for job in args.jobs:
        arm, seed = job.split(":")
        jobs.append((arm, int(seed), run_dir(arm, int(seed))))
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
    sets = (val, panel)
    uids = [str(u) for u in list(val.B.uids) + list(panel.B.uids)]
    material = np.array([u.split("/")[0] for u in uids])
    volts = pad_cat([to_np(s.volts) for s in sets])
    count = np.concatenate([to_np(s.count).astype(int) for s in sets])
    widx = np.concatenate([to_np(s.idx).astype(int) for s in sets])
    jgen = np.concatenate([to_np(s.jgen).astype(float) * v3.J0 * 1000 for s in sets])  # mA/cm2
    model = E.v20.JointPair(E.v13.Net13(val.x.shape[1])).to(dev)
    for arm, seed, folder in jobs:
        name = f"{arm}_seed{seed}"
        if (out / f"{name}.json").exists():
            print(f"skip {name}: already done", flush=True); continue
        cfg = check_run(folder, arm, seed)
        state = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        if int(state["epoch"]) != EPOCHS:
            raise SystemExit(f"{folder}/last.pt: epoch {state['epoch']}, E14 reads the last checkpoint at {EPOCHS}")
        model.load_state_dict(state["model"], strict=True); model.eval()
        parts = []
        for data in sets:
            d, pool = E.evaluate_set(model, data, st)
            d.update(W.window_fom(model, data, st))
            parts.append((d, pool, curves(model, data, st)))
        devd = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
        cur = {c: pad_cat([p[2][c] for p in parts]) for c in CURVES}
        vgrid = fit(volts, cur["T"].shape[1])
        meas = e14.measures(cur["T"], cur["T_ref"], cur["IG"], cur["IR_pred"], cur["IR_true"], vgrid, count, widx)
        s = {"protocol": "experiments v27, E14", "arm": arm, "seed": seed, "checkpoint": "last",
             "epoch": int(state["epoch"]), "run": str(folder), "config": cfg, "device": dev,
             "full_curve": e14.summary(devd), "set374": W.summary(devd, [p[1] for p in parts], W.SUBSET),
             "sign": e14.sign_table(meas),
             "quadrature_gap_max": {k: float(meas[k].max()) for k in ("t_quadrature_gap", "ref_quadrature_gap")}}
        np.savez(out / f"{name}.npz", uid=np.asarray(uids), material=material, volts=vgrid, count=count,
                 window_idx=widx, jgen_mAcm2=jgen, **devd, **meas, **{f"curve_{c}": cur[c] for c in CURVES})
        (out / f"{name}.json").write_text(json.dumps(s, indent=1) + "\n")
        f, g = s["full_curve"], s["sign"]
        print(f"{name} (ep {s['epoch']}, {dev}): 374 full-curve PCE MAE {f['pce_MAE_pp']:.4f} pp | within 1 % "
              f"{f['within_1pct']} | window PCE MAE {f['pce_w_MAE_pp']:.5f} pp | curves with sign error "
              f"{g['curves_with_sign_error']}", flush=True)
    print("EVAL E14 DONE", flush=True)


if __name__ == "__main__":
    main()
