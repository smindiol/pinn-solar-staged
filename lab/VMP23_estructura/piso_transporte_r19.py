"""dPV floor of the transport residual in the r19 form (operator, 2026-12-06), to fix tau_K.

On the stored dPV states of the MPP window of the TRAIN split (data property, no model; the 374 validation devices are
not touched), with the same deltapv-stencil transport residual and face masks as residuos_realistas.py
(requerido.fd_residuals: J - mu n_face dphi_q / h, n_face the geometric mean, junction faces excluded):
  r18 form  |res| h / (mu n_face) in mV        (reproduces the method behind the r18 floor, for comparison)
  r19 form  |res| / J_gen                       (current error relative to the generation current, tau_K candidate)
Also reports the size of |j| = |J| / J_gen on the same faces. Median, p95, p99, max and RMSE per carrier.
Writes piso_transporte_r19.json next to this script.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import requerido as RQ  # noqa: E402

IR = RQ.IR
P, pilot, v10, dd, v3 = IR.P, IR.pilot, IR.v10, IR.dd, IR.P.v3
from cpts import data_m  # noqa: E402


def stats(a):
    a = np.concatenate(a)
    return {"n": int(a.size), "median": float(np.median(a)), "p95": float(np.quantile(a, .95)),
            "p99": float(np.quantile(a, .99)), "max": float(a.max()), "rmse": float(np.sqrt(np.mean(a ** 2)))}


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = v10.fixed_root()
    refs, rows = pilot.split_refs(root, "train")
    data = pilot.load_data(refs, data_m.xi_specs(rows), dev)
    B, vth_mV = data.B, 1000 * v3.VTH
    acc = {key: [] for key in ("r18_n_mV", "r18_p_mV", "r19_n", "r19_p", "abs_jn", "abs_jp")}
    for r_ in torch.arange(len(data.d), device=dev).split(24):
        d, k = data.d[r_], data.k[r_]
        pot = B.POT[d, k].double()
        phi, phin, phip = pot[..., 0], pot[..., 1], pot[..., 2]
        jn, jp = B.JN[d, k].double(), B.JP[d, k].double()
        res = RQ.fd_residuals(data, d, k, phi, phin, phip, jn, jp)
        m, _, _ = P.v6.cell(data, d)
        n, p = dd.n_density(m, phi, phin), dd.p_density(m, phi, phip)
        nf, pf = (n[:, :-1] * n[:, 1:]).sqrt(), (p[:, :-1] * p[:, 1:]).sqrt()
        h = B.XD[d].double().diff(dim=1)
        jg = data.jgen[d].double()[:, None]
        rn, mn = res["transporte_n"]
        rp, mp = res["transporte_p"]
        mn, mp = mn.expand_as(rn), mp.expand_as(rp)
        acc["r18_n_mV"].append((rn * h / (m.mn * nf) * vth_mV)[mn].abs().cpu().numpy())
        acc["r18_p_mV"].append((rp * h / (m.mp * pf) * vth_mV)[mp].abs().cpu().numpy())
        acc["r19_n"].append((rn / jg)[mn].abs().cpu().numpy())
        acc["r19_p"].append((rp / jg)[mp].abs().cpu().numpy())
        acc["abs_jn"].append((jn / jg)[mn].abs().cpu().numpy())
        acc["abs_jp"].append((jp / jg)[mp].abs().cpu().numpy())
    out = {"states": int(len(data.d)), "devices": int(B.D), "split": "train, MPP window",
           "summary": {key: stats(v) for key, v in acc.items()}}
    for key, s in out["summary"].items():
        print(f"{key}: median {s['median']:.3e} p95 {s['p95']:.3e} p99 {s['p99']:.3e} max {s['max']:.3e} "
              f"rmse {s['rmse']:.3e} (n {s['n']})", flush=True)
    (HERE / "piso_transporte_r19.json").write_text(json.dumps(out, indent=1) + "\n")
    print("PISO r19 DONE", flush=True)


if __name__ == "__main__":
    main()
