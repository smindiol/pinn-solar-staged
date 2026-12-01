"""Validation inference: residuals of the trained networks in multiples of the base tau (operator, 2026-11-28).

Models: VMP22 pois-cont best.pt (the arm selected in the paper; VMP22 decoder with T and hard Robin, through
pilot.context / pilot.evaluate_at) and VMP23 best.pt (pilot23 decoder). Same residual code for both:
  nodes (1..N-2 without jl-1..jr+1): poisson -eps phi'' - (p - n + N_dop) with phi'' by autograd AND by the
        deltapv stencil on the network's own nodal phi ((D_{i+1/2} - D_{i-1/2}) / ave_dx); continuidad_n/p.
  faces (without the 5 faces around the junction): transporte_n/p = J - mu n phi_q' (autograd at the face).
  contacts: Robin rows (J at the first/last face, density at the contact node).
tau = the VMP23 bases (train max per-device RMSE of dPV with the same definitions). Reported per scope (MPP window,
complete curves): pooled RMSE / tau and the per-device RMSE / tau (median, p95, max); and dPV's own val value / tau.
Writes resultados_inferencia_residuos.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot23 as P  # noqa: E402

E, pilot, v10, v13, v20, dd = P.E, P.pilot, P.v10, P.v13, P.v20, P.dd
from cpts import data_m  # noqa: E402

N = 500
KEYS = ("poisson", "poisson_fd", "continuidad_n", "continuidad_p", "transporte_n", "transporte_p", "robin_n", "robin_p")
MODELS = {"VMP22_pois-cont": Path("/media/labdatos/DATOS/TDG/VMP22_earlystop/pois-cont/best.pt"),
          "VMP23": Path("/media/labdatos/DATOS/TDG/VMP23_piloto50/seed_1/best.pt")}


def fields_vmp22(model, data, st, d, k):
    ctx = pilot.context(model, data, st, d, k)

    def at(s):
        pot, (jn, jp) = pilot.evaluate_at(model, data, st, d, s, ctx)
        return pot[0], pot[1], pot[2], jn, jp
    return at


def fields_vmp23(model, data, st, d, k):
    c = P.ctx_of(data, st, d, k)

    def at(s):
        b = P.forward(model, data, c, s)
        return b.phi, b.phin, b.phip, b.jn, b.jp
    return at


def residuals(at, data, d, k):
    B = data.B
    m, _, _ = P.v6.cell(data, d)
    L = data.length[d].double()
    s_n = B.S[d].double().clone().requires_grad_()
    s_f = data.sf[d].double().clone().requires_grad_()
    phi, phin, phip, jn, jp = at(s_n)
    phi_f, phin_f, phip_f, jn_f, jp_f = at(s_f)
    g = lambda y, s, graph=False: torch.autograd.grad(y.sum(), s, create_graph=graph, retain_graph=True)[0] / L
    dphi = g(phi, s_n, True)
    ddphi = g(dphi, s_n)
    djn, djp = g(jn, s_n), g(jp, s_n)
    dn_f, dp_f = g(phin_f, s_f), g(phip_f, s_f)
    x = B.XD[d].double(); h = x.diff(dim=1); ave = (h[:, :-1] + h[:, 1:]) / 2
    D = phi.diff(dim=1) / h
    dd_fd = torch.full_like(phi, float("nan")); dd_fd[:, 1:-1] = (D[:, 1:] - D[:, :-1]) / ave
    n, p = dd.n_density(m, phi, phin), dd.p_density(m, phi, phip)
    R = dd.recombination(m, n, p)
    G, nd = B.G[d].double(), B.ND[d].double()
    nf, pf = dd.n_density(m, phi_f, phin_f), dd.p_density(m, phi_f, phip_f)
    v = B.V[d, k][:, None].double()
    neq = dd.n_density(m, B.PHI0[d][:, None].double(), torch.zeros_like(v))
    peq = dd.p_density(m, B.PHIL[d][:, None].double() + v, -v)
    jl, _ = E.junction_nodes(data, d)
    i = torch.arange(N, device=d.device)[None]; jl_ = jl[:, None]
    mn_ = (i >= 1) & (i <= N - 2) & ((i < jl_ - 1) | (i > jl_ + 2))
    f = torch.arange(N - 1, device=d.device)[None]
    mf_ = (f < jl_ - 2) | (f > jl_ + 2)
    out = {"poisson": (-m.eps * ddphi - (p - n + nd), mn_), "poisson_fd": (-m.eps * dd_fd - (p - n + nd), mn_),
           "continuidad_n": (djn + G - R, mn_), "continuidad_p": (djp - G + R, mn_),
           "transporte_n": (jn_f - m.mn * nf * dn_f, mf_), "transporte_p": (jp_f - m.mp * pf * dp_f, mf_),
           "robin_n": ((jn_f[:, :1] - B.Snl * (n[:, :1] - neq)), torch.ones_like(jl_, dtype=torch.bool)),
           "robin_p": ((jp_f[:, -1:] - B.Spr * (p[:, -1:] - peq)), torch.ones_like(jl_, dtype=torch.bool))}
    return {key: (r.detach(), msk.expand_as(r)) for key, (r, msk) in out.items()}


def run(make, model, data, st, d_all, k_all, tau):
    D = data.B.D
    sq = {key: torch.zeros(D, dtype=torch.float64, device=d_all.device) for key in KEYS}
    cnt = {key: torch.zeros(D, dtype=torch.float64, device=d_all.device) for key in KEYS}
    for rows in torch.arange(len(d_all), device=d_all.device).split(24):
        d, k = d_all[rows], k_all[rows]
        res = residuals(make(model, data, st, d, k), data, d, k)
        for key, (r, msk) in res.items():
            sq[key].index_add_(0, d, torch.where(msk, r.square(), torch.zeros_like(r)).sum(1))
            cnt[key].index_add_(0, d, msk.sum(1).double())
    out = {}
    for key in KEYS:
        t = tau["poisson" if key == "poisson_fd" else key]
        dev = ((sq[key] / cnt[key]).sqrt() / t).cpu().numpy()
        out[key] = {"pooled_x": float((sq[key].sum() / cnt[key].sum()).sqrt()) / t, "device_median_x": float(np.median(dev)),
                    "device_p95_x": float(np.quantile(dev, .95)), "device_max_x": float(dev.max())}
    return out


def dpv_reference(tau):
    t = json.loads((HERE / "resultados_tau.json").read_text())["splits"]["val"]
    f = json.loads((HERE / "resultados_tau_caras.json").read_text())["splits"]["val"]["no_junction_5faces"]
    c = json.loads((HERE / "resultados_tau_contacto.json").read_text())["splits"]["val"]["face"]
    ref = {}
    for scope in ("all", "window"):
        blk = t[scope]["no_junction_2"]
        ref[scope] = {k: {"max_x": blk[k]["max"] / tau[k], "median_x": blk[k]["median"] / tau[k]}
                      for k in ("poisson", "continuidad_n", "continuidad_p")}
    for k in ("transporte_n", "transporte_p"):
        ref["all"][k] = {"max_x": f[f"{k}_geo"]["max"] / tau[k], "median_x": f[f"{k}_geo"]["median"] / tau[k]}
    for k in ("robin_n", "robin_p"):
        ref["all"][k] = {"max_x": c[k]["tau_max"] / tau[k], "median_x": c[k]["device_rmse"]["median"] / tau[k]}
    return ref


def main():
    dev = "cuda"
    tau = P.read_tau()
    root = v10.fixed_root()
    refs, rows = pilot.split_refs(root, "train")
    specs = data_m.xi_specs(rows)
    train = pilot.load_data(refs, specs, dev)
    st = v10.Stats8(train, torch.arange(train.B.D, device=dev))
    val = pilot.load_data(pilot.split_refs(root, "val")[0], specs, dev)
    del train
    result = {"tau": tau, "dpv_val": dpv_reference(tau), "models": {}}
    scopes = {"MPP_window": (val.d, val.k), "complete_curves": val.B.VM.nonzero(as_tuple=True)}
    for name, path in MODELS.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if name.startswith("VMP22"):
            mine = st.as_dict()
            extra = sorted(set(ck["stats"]) - set(mine))
            if set(mine) - set(ck["stats"]):
                raise ValueError("faltan escalas en el checkpoint")
            v20.check_stats(mine, {key: ck["stats"][key] for key in mine}, "train versus checkpoint")
            print(f"escalas de train = checkpoint (claves extra del checkpoint: {extra})", flush=True)
            model = v20.JointPair(v13.Net13(val.x.shape[1])).to(dev); make = fields_vmp22
        else:
            model = P.Net23(val.x.shape[1]).to(dev); make = fields_vmp23
        model.load_state_dict(ck["model"], strict=True); model.eval(); model.requires_grad_(False)
        result["models"][name] = {"checkpoint": str(path), "epoch": ck.get("epoch"), "scopes": {}}
        for scope, (d_all, k_all) in scopes.items():
            r = run(make, model, val, st, d_all, k_all, tau)
            result["models"][name]["scopes"][scope] = r
            print(f"[{name} / {scope}] " + " ".join(f"{k}={v['pooled_x']:.2e}x" for k, v in r.items()), flush=True)
        (HERE / "resultados_inferencia_residuos.json").write_text(json.dumps(result, indent=1) + "\n")
    print("INFERENCIA DONE", flush=True)


if __name__ == "__main__":
    main()
