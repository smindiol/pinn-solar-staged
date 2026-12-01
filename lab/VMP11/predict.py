"""VMP11 predictions on the real val (best.pt of each arm): per-device errors, data/physics losses, profiles, J-V curves.

Writes <results>/predict.json. Read-only on the models; test is never read."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vmp11 as v11  # noqa: E402

v10, v6, v5, v3 = v11.v10, v11.v6, v11.v5, v11.v3
K, PHYS, DATA = v11.K, v11.PHYS, v11.DATA
MA = 1e3 * v3.J0                       # dimensionless current -> mA/cm^2


def load(arm, results, n_in, dev):
    model = v6.VMP6Net(n_in).to(dev)
    ck = torch.load(results / arm / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["step"]


@torch.no_grad()
def per_device(model, va, st, chunk=40):
    """PCE on the window the V_mp head places (as evaluate6), plus V_mp / J_mp of that predicted curve."""
    D = va.B.D
    vmp_hat = model.voc(va.x).squeeze(-1).double().cpu().numpy() * st.vmp_std + st.vmp_mean
    lo = np.maximum(1, np.rint(vmp_hat / v5.STEP_V) - 6)
    volts = (lo[:, None] + np.arange(K)) * v5.STEP_V
    Ts = []
    for a in range(0, D, chunk):
        ids = torch.arange(a, min(a + chunk, D), device=va.x.device)
        d = ids[:, None].expand(-1, K).reshape(-1)
        v = torch.as_tensor(volts[a:a + len(ids)].reshape(-1) / v3.VTH, dtype=torch.float64, device=d.device)
        Ts.append(v6.state6(model, va, d, v, st)[3])
    J = (v3.J0 * va.jgen[:, None] * torch.cat(Ts).reshape(D, K)).cpu().numpy()
    _, pce_hat = v5.window_power(volts, J, va.p_in)
    pv = np.array([v3.pce.calc_pmax(v, j * 1e4) for v, j in zip(volts, J)])
    ref = va.target[:, 0]
    return {"pce_pred_pct": (100 * pce_hat).tolist(), "pce_err_pp": ((pce_hat - ref) * v3.UNIT["pce"]).tolist(),
            "pce_rel_pct": (100 * (pce_hat - ref) / ref).tolist(),
            "vmp_head_err_mV": (1e3 * (vmp_hat - va.vmp)).tolist(),
            "vmp_curve_err_mV": (1e3 * (pv[:, 1] - va.vmp)).tolist(),
            "jmp_err_mAcm2": (0.1 * pv[:, 0] / pv[:, 1] - 0.1 * va.pmax_true / va.vmp).tolist()}


@torch.no_grad()
def losses(model, va, st, chunk=20):
    """Every data term and every (scaled) physics term on all val devices, mean over devices."""
    D, acc = va.B.D, {}
    for a in range(0, D, chunk):
        ids = torch.arange(a, min(a + chunk, D), device=va.x.device)
        terms, _, _ = v10.terms8(model, va, st, ids, len(ids), True)
        for n, t in terms.items():
            acc[n] = acc.get(n, 0.0) + float(t) * len(ids)
    return {n: x / D for n, x in acc.items()}


@torch.no_grad()
def profile(model, va, st, d0):
    """Potentials and currents at the window centre voltage of device d0, predicted vs stored."""
    k0 = int(va.idx[d0, 6])
    d = torch.tensor([d0], device=va.x.device)
    v = va.B.V[d, k0]
    pot, Jn, Jp, T, _, _ = v10.state8(model, va, d, v, st)
    B = va.B
    nd = B.ND[d0].cpu().numpy()
    flips = np.nonzero(np.sign(nd[1:]) != np.sign(nd[:-1]))[0]
    s_np = B.S[d0].cpu().numpy()
    junction = [float((s_np[i] + s_np[i + 1]) / 2) for i in flips]          # N_D sign change = p-n interface
    return {"V": float(v[0] * v3.VTH), "s": B.S[d0].cpu().tolist(), "sf": va.sf[d0].cpu().tolist(),
            "junction_s": junction,
            "pred": {"phi": pot[0][0].cpu().tolist(), "phi_n": pot[1][0].cpu().tolist(),
                     "phi_p": pot[2][0].cpu().tolist(), "Jn": (MA * Jn[0]).cpu().tolist(),
                     "Jp": (MA * Jp[0]).cpu().tolist()},
            "stored": {"phi": B.POT[d0, k0, :, 0].cpu().tolist(), "phi_n": B.POT[d0, k0, :, 1].cpu().tolist(),
                       "phi_p": B.POT[d0, k0, :, 2].cpu().tolist(), "Jn": (MA * B.JN[d0, k0]).cpu().tolist(),
                       "Jp": (MA * B.JP[d0, k0]).cpu().tolist()}}


@torch.no_grad()
def jv_curve(model, va, st, d0):
    """Predicted terminal current at every stored voltage of device d0 (outside the window = extrapolation)."""
    n = int(va.count[d0])
    d = torch.full((n,), d0, device=va.x.device)
    k = torch.arange(n, device=va.x.device)
    T = v10.state8(model, va, d, va.B.V[d, k], st)[3]
    B = va.B
    stored = MA * (B.JN[d0, :n] + B.JP[d0, :n]).mean(-1)
    w = va.idx[d0].cpu().numpy()
    return {"V": va.volts[d0, :n].tolist(), "pred": (MA * va.jgen[d0] * T).cpu().tolist(),
            "stored": stored.cpu().tolist(), "window": [float(va.volts[d0, w[0]]), float(va.volts[d0, w[-1]])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=v10.fixed_root())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=50, help="random val devices shown")
    ap.add_argument("--out", type=Path, default=None, help="default <results>/predict.json")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    devs, specs = v3.load_split(args.data, "train")
    tr = v5.Data5(devs, dev)
    del devs
    vdevs = v3.load_split(args.data, "val", specs)[0]
    va = v5.Data5(vdevs, dev)
    st = v10.Stats8(tr, torch.arange(tr.B.D, device=dev))
    n_in = tr.x.shape[1]
    from cpts import MATERIALS  # noqa: E402
    n_u = n_in - len(MATERIALS)
    xi = va.x.cpu().numpy()
    out = {"uid": [r.uid for r, _, _ in vdevs], "material": [r.material for r, _, _ in vdevs],
           "pce_true_pct": (100 * va.target[:, 0]).tolist(), "vmp_true_V": va.vmp.tolist(),
           "inputs": xi[:, :n_u].tolist(), "input_names": [n for n, _ in v10.data_m.XI_PARAMS][:n_u], "arms": {}}
    pick = sorted(np.random.default_rng(args.seed).choice(va.B.D, args.n, replace=False).tolist())
    models = {}
    for arm in ("data", "phys"):
        model, step = load(arm, args.results, n_in, dev)
        models[arm] = model
        pdv = per_device(model, va, st)
        out["arms"][arm] = {"best_step": step, "per_device": pdv, "val_losses": losses(model, va, st)}
        print(arm, step, "PCE MAE", float(np.abs(pdv["pce_err_pp"]).mean()), out["arms"][arm]["val_losses"], flush=True)
    worst = {a: int(np.argmax(np.abs(out["arms"][a]["per_device"]["pce_err_pp"]))) for a in models}
    out["picked"] = pick
    out["worst"] = worst
    show = list(dict.fromkeys(pick + [worst["data"], worst["phys"]]))
    out["profiles"] = {str(d0): {a: profile(m, va, st, d0) for a, m in models.items()} for d0 in show}
    out["jv"] = {str(d0): {a: jv_curve(m, va, st, d0) for a, m in models.items()} for d0 in show}
    dst = args.out or args.results / "predict.json"
    dst.write_text(json.dumps(out))
    print("picked", len(pick), "worst", worst, "->", dst)


if __name__ == "__main__":
    main()
