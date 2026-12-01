"""VMP22 'all' arm (Poisson + SG + continuity), best.pt, val MPP window only (operator, 2026-11-28).
1. MSE of phi, phi_n, phi_p (nodes, kT^2) and Jn, Jp (faces; dimensionless and (mA/cm^2)^2).
2. Required accuracy: blend every field as dPV + alpha (network - dPV) (same error shape, scaled by alpha) and evaluate
   the residuals with the deltapv stencils on the 500-node grid (phi'' from face slopes, J' = dJ_face / ave_dx,
   face slopes and face densities for transport, face-form Robin), same masks as inferir_residuos. Report residual
   RMSE / dPV RMSE per alpha; the required MSE of a field for a target ratio is alpha^2 * MSE.
Writes resultados_requerido.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inferir_residuos as IR  # noqa: E402

P, E, pilot, v10, v13, v20, dd, v3 = IR.P, IR.E, IR.pilot, IR.v10, IR.v13, IR.v20, IR.dd, IR.P.v3
from cpts import data_m  # noqa: E402

N = 500
ALPHAS = (1, .3, .1, .03, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
KEYS = ("poisson", "continuidad_n", "continuidad_p", "transporte_n", "transporte_p", "robin_n", "robin_p")
PATH = "/media/labdatos/DATOS/TDG/VMP22_earlystop/all/best.pt"


def fd_residuals(data, d, k, phi, phin, phip, jn, jp):
    B = data.B
    m, _, _ = P.v6.cell(data, d)
    x = B.XD[d].double(); h = x.diff(dim=1); ave = (h[:, :-1] + h[:, 1:]) / 2
    D = phi.diff(dim=1) / h
    ddphi = torch.full_like(phi, float("nan")); ddphi[:, 1:-1] = (D[:, 1:] - D[:, :-1]) / ave
    djn = torch.full_like(phi, float("nan")); djn[:, 1:-1] = jn.diff(dim=1) / ave
    djp = torch.full_like(phi, float("nan")); djp[:, 1:-1] = jp.diff(dim=1) / ave
    n, p = dd.n_density(m, phi, phin), dd.p_density(m, phi, phip)
    R = dd.recombination(m, n, p)
    G, nd = B.G[d].double(), B.ND[d].double()
    nf, pf = (n[:, :-1] * n[:, 1:]).sqrt(), (p[:, :-1] * p[:, 1:]).sqrt()
    v = B.V[d, k][:, None].double()
    neq = dd.n_density(m, B.PHI0[d][:, None].double(), torch.zeros_like(v))
    peq = dd.p_density(m, B.PHIL[d][:, None].double() + v, -v)
    jl, _ = E.junction_nodes(data, d)
    i = torch.arange(N, device=d.device)[None]; jl_ = jl[:, None]
    mn_ = ((i >= 1) & (i <= N - 2) & ((i < jl_ - 1) | (i > jl_ + 2))).expand(len(d), -1)
    f = torch.arange(N - 1, device=d.device)[None]
    mf_ = ((f < jl_ - 2) | (f > jl_ + 2)).expand(len(d), -1)
    one = torch.ones(len(d), 1, dtype=torch.bool, device=d.device)
    return {"poisson": (-m.eps * ddphi - (p - n + nd), mn_), "continuidad_n": (djn + G - R, mn_),
            "continuidad_p": (djp - G + R, mn_),
            "transporte_n": (jn - m.mn * nf * phin.diff(dim=1) / h, mf_),
            "transporte_p": (jp - m.mp * pf * phip.diff(dim=1) / h, mf_),
            "robin_n": (jn[:, :1] - B.Snl * (n[:, :1] - neq), one),
            "robin_p": (jp[:, -1:] - B.Spr * (p[:, -1:] - peq), one)}


def main():
    dev = "cuda"
    root = v10.fixed_root()
    refs, rows = pilot.split_refs(root, "train")
    specs = data_m.xi_specs(rows)
    train = pilot.load_data(refs, specs, dev)
    st = v10.Stats8(train, torch.arange(train.B.D, device=dev)); nx = train.x.shape[1]
    del train
    val = pilot.load_data(pilot.split_refs(root, "val")[0], specs, dev)
    B = val.B
    ck = torch.load(PATH, map_location="cpu", weights_only=False)
    model = v20.JointPair(v13.Net13(nx)).to(dev); model.load_state_dict(ck["model"], strict=True)
    model.eval(); model.requires_grad_(False)
    names = ("phi", "phi_n", "phi_p", "Jn", "Jp")
    sq_f = dict.fromkeys(names, 0.); cnt_f = dict.fromkeys(names, 0)
    absmax = dict.fromkeys(names, 0.)
    sq = {a: dict.fromkeys(KEYS, 0.) for a in ALPHAS + (0,)}; cnt = {a: dict.fromkeys(KEYS, 0) for a in ALPHAS + (0,)}
    with torch.no_grad():
        for r_ in torch.arange(len(val.d), device=dev).split(24):
            d, k = val.d[r_], val.k[r_]
            at = IR.fields_vmp22(model, val, st, d, k)
            net_n = at(B.S[d].double()); net_f = at(val.sf[d].double())
            net = (net_n[0], net_n[1], net_n[2], net_f[3], net_f[4])
            pot = B.POT[d, k].double()
            ref = (pot[..., 0], pot[..., 1], pot[..., 2], B.JN[d, k].double(), B.JP[d, k].double())
            for name, a, b in zip(names, net, ref):
                e = (a.double() - b)
                sq_f[name] += float(e.square().sum()); cnt_f[name] += e.numel()
                absmax[name] = max(absmax[name], float(e.abs().max()))
            for alpha in (0,) + ALPHAS:
                fields = [b + alpha * (a.double() - b) for a, b in zip(net, ref)]
                for key, (r, msk) in fd_residuals(val, d, k, *fields).items():
                    sq[alpha][key] += float(torch.where(msk, r.square(), torch.zeros_like(r)).nan_to_num(0).sum())
                    cnt[alpha][key] += int(msk.sum())
    rm = {a: {key: (sq[a][key] / cnt[a][key]) ** .5 for key in KEYS} for a in sq}
    ratio = {a: {key: rm[a][key] / rm[0][key] for key in KEYS} for a in ALPHAS}
    mse = {name: sq_f[name] / cnt_f[name] for name in names}
    J0mA = 1000 * v3.J0
    out = {"checkpoint": PATH, "epoch": ck.get("epoch"), "mse": mse,
           "mse_J_mA_cm2_sq": {n_: mse[n_] * J0mA ** 2 for n_ in ("Jn", "Jp")}, "max_abs_error": absmax,
           "dpv_rmse": rm[0], "ratio_vs_dpv": {str(a): v for a, v in ratio.items()}}
    need = {}
    for target in (100., 10., 1.):
        need[str(target)] = {}
        for key in KEYS:
            ok = [a for a in ALPHAS if ratio[a][key] <= target]
            need[str(target)][key] = max(ok) if ok else None
    out["alpha_needed"] = need
    (HERE / "resultados_requerido.json").write_text(json.dumps(out, indent=1) + "\n")
    print("MSE " + json.dumps(mse)); print("MSE J (mA/cm2)^2 " + json.dumps(out["mse_J_mA_cm2_sq"]))
    for a in ALPHAS:
        print(f"alpha={a:g}: " + " ".join(f"{k_}={v:.2e}" for k_, v in ratio[a].items()), flush=True)
    print("alpha needed " + json.dumps(need), flush=True)


if __name__ == "__main__":
    main()
