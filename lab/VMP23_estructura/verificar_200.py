"""Is the 200-point construction sound? (operator, 2026-11-28). VMP22 'all' best.pt (VMP22 hard decoder), val MPP window.
A. Realistic residuals in CONTINUOUS form (autograd on the network) at the 200 points of pilot23.draw (5 + 5 contact
   indices, 190 with c = 0.5), against the same residuals at every node/face (continuous) and the DISCRETE deltapv-
   stencil values of residuos_realistas.py:
     Poisson (-eps phi'' - (p - n + N)) / max(n, p, |N|) at nodes; continuity (J' +- (G - R)) / Gmax at nodes;
     transport (J / (mu n) - phi_q') * h in mV at faces. Junction nodes jl-1..jl+2 and faces jl-2..jl+2 excluded.
B. T from the 200 sampled nodes (trapezoid of G - R over the sorted sampled positions) against T over all nodes (the
   decoder's t_phys): relative error and terminal-current error in mA/cm^2.
C. Cost of one training step (float32, batch 64 states): (i) hybrid = decoder context on 500 nodes (T, data) +
   second-order physics at the 200 points; (ii) 200 points only (no full-grid pass). Time and peak memory.
Writes resultados_verificar_200.json."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import requerido as RQ  # noqa: E402

IR = RQ.IR
P, E, pilot, v10, v13, v20, dd, v3, v6 = IR.P, IR.E, IR.pilot, IR.v10, IR.v13, IR.v20, IR.dd, IR.P.v3, IR.P.v6
from cpts import data_m  # noqa: E402

N = 500
VTH_MV = 1000 * v3.VTH


def continuous_scaled(model, val, st, d, k, graph=False):
    """Full-grid continuous scaled residuals [M, N] / [M, N-1] (+ masks)."""
    B = val.B
    at = IR.fields_vmp22(model, val, st, d, k)
    m, _, _ = v6.cell(val, d)
    L = val.length[d].double()[:, None] if val.length[d].dim() == 1 else val.length[d].double()
    s_n = B.S[d].double().clone().requires_grad_(); s_f = val.sf[d].double().clone().requires_grad_()
    phi, phin, phip, jn, jp = at(s_n)
    phi_f, phin_f, phip_f, jn_f, jp_f = at(s_f)
    g = lambda y, s, gr=False: torch.autograd.grad(y.sum(), s, create_graph=gr or graph, retain_graph=True)[0] / L
    ddphi = g(g(phi, s_n, True), s_n); djn = g(jn, s_n); djp = g(jp, s_n)
    dn_f, dp_f = g(phin_f, s_f), g(phip_f, s_f)
    n, p = dd.n_density(m, phi, phin), dd.p_density(m, phi, phip)
    R = dd.recombination(m, n, p); G = B.G[d].double(); nd = B.ND[d].double()
    qs = torch.maximum(torch.maximum(n, p), nd.abs()).detach()
    gmax = B.GMAX[d].double()[:, None]
    nf, pf = dd.n_density(m, phi_f, phin_f), dd.p_density(m, phi_f, phip_f)
    h = B.XD[d].double().diff(dim=1)
    mn_f = m.mn[:, :-1] if m.mn.dim() == 2 and m.mn.shape[1] == N else m.mn
    mp_f = m.mp[:, :-1] if m.mp.dim() == 2 and m.mp.shape[1] == N else m.mp
    jl, _ = E.junction_nodes(val, d)
    i = torch.arange(N, device=d.device)[None]; jl_ = jl[:, None]
    mn_ = ((i >= 1) & (i <= N - 2) & ((i < jl_ - 1) | (i > jl_ + 2))).expand(len(d), -1)
    f = torch.arange(N - 1, device=d.device)[None]
    mf_ = ((f < jl_ - 2) | (f > jl_ + 2)).expand(len(d), -1)
    out = {"poisson": ((-m.eps * ddphi - (p - n + nd)) / qs, mn_),
           "continuidad_n": ((djn + G - R) / gmax, mn_), "continuidad_p": ((djp - G + R) / gmax, mn_),
           "transporte_n_mV": ((jn_f / (mn_f * nf) - dn_f) * h * VTH_MV, mf_),
           "transporte_p_mV": ((jp_f / (mp_f * pf) - dp_f) * h * VTH_MV, mf_)}
    return {key: (r.detach(), msk) for key, (r, msk) in out.items()}


def stats(a):
    a = np.abs(np.concatenate(a))
    return {"median": float(np.median(a)), "p95": float(np.quantile(a, .95)), "rmse": float(np.sqrt(np.mean(a ** 2)))}


def main():
    dev = "cuda"
    root = v10.fixed_root()
    refs, rows = pilot.split_refs(root, "train")
    specs = data_m.xi_specs(rows)
    train = pilot.load_data(refs, specs, dev)
    st = v10.Stats8(train, torch.arange(train.B.D, device=dev)); nx = train.x.shape[1]
    W_tr = P.load_window(train, refs, "train", root)
    vrefs = pilot.split_refs(root, "val")[0]
    val = pilot.load_data(vrefs, specs, dev)
    Wv = P.load_window(val, vrefs, "val", root)
    B = val.B
    model = v20.JointPair(v13.Net13(nx)).to(dev)
    model.load_state_dict(torch.load(RQ.PATH, map_location="cpu", weights_only=False)["model"], strict=True)
    model.eval(); model.requires_grad_(False)
    gen = torch.Generator(device=dev).manual_seed(0)
    full, samp = {}, {}
    t_err, j_err = [], []
    for r_ in torch.arange(len(val.d), device=dev).split(24):
        d, k = val.d[r_], val.k[r_]
        res = continuous_scaled(model, val, st, d, k)
        idx = P.draw(Wv, r_, gen)                                   # [M, 200] in 0..N-2
        node_sel = torch.zeros(len(d), N, dtype=torch.bool, device=dev).scatter_(1, idx, True)
        face_sel = torch.zeros(len(d), N - 1, dtype=torch.bool, device=dev).scatter_(1, idx, True)
        for key, (r, msk) in res.items():
            sel = node_sel if r.shape[1] == N else face_sel
            full.setdefault(key, []).append(r[msk].cpu().numpy())
            samp.setdefault(key, []).append(r[msk & sel].cpu().numpy())
        with torch.no_grad():
            ctx = pilot.context(model, val, st, d, k)
            m, XD, G = v6.cell(val, d)
            R = dd.recombination(m, dd.n_density(m, ctx.pot[0], ctx.pot[1]), dd.p_density(m, ctx.pot[0], ctx.pot[2]))
            gr = (G - R).double(); x = XD.double(); jg = val.jgen[d].double()
            nodes = torch.cat((torch.zeros_like(idx[:, :1]), idx, torch.full_like(idx[:, :1], N - 1)), 1).unique(dim=1) \
                if False else None
            Ts = []
            for row in range(len(d)):
                ii = torch.unique(torch.cat((idx[row], idx.new_tensor([0, N - 1]))))
                Ts.append(torch.trapz(gr[row, ii], x[row, ii]))
            Ts = torch.stack(Ts) / jg
            Tf = ctx.T[:, 0].double()
            t_err.append(((Ts - Tf).abs() / Tf.abs()).cpu().numpy())
            j_err.append(((Ts - Tf).abs() * jg * v3.J0 * 1000).cpu().numpy())
    out = {"A_continuous_all_points": {k_: stats(v) for k_, v in full.items()},
           "A_continuous_200_points": {k_: stats(v) for k_, v in samp.items()},
           "A_discrete_reference": json.loads((HERE / "resultados_residuos_realistas.json").read_text())["entrenada_all"],
           "B_T_from_200": {"rel_error": stats(t_err), "J_error_mA_cm2": stats(j_err)}}
    for k_ in full:
        a, b = out["A_continuous_all_points"][k_], out["A_continuous_200_points"][k_]
        print(f"{k_:16s} all: med {a['median']:.2e} p95 {a['p95']:.2e} rmse {a['rmse']:.2e} | 200: med {b['median']:.2e} "
              f"p95 {b['p95']:.2e} rmse {b['rmse']:.2e}", flush=True)
    print("T from 200 points: " + json.dumps(out["B_T_from_200"]), flush=True)
    (HERE / "resultados_verificar_200.json").write_text(json.dumps(out, indent=1) + "\n")
    # C. cost of one training step, batch 64, float32
    model.train(); model.requires_grad_(True)
    rows_ = torch.arange(64, device=dev)
    d, k = train.d[rows_], train.k[rows_]
    for name in ("hibrido_500_mas_200", "solo_200"):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            idx = P.draw(W_tr, rows_, gen)
            if name == "hibrido_500_mas_200":
                ctx = pilot.context(model, train, st, d, k)
                loss = sum((ctx.pot[c] - train.B.POT[d, k, :, c].double()).square().mean() for c in range(3))
                s = train.B.S[d].double().gather(1, idx).clone().requires_grad_()
                pot, (jn, jp) = pilot.evaluate_at(model, train, st, d, s, ctx)
            else:
                Bt = train.B
                s = Bt.S[d].double().gather(1, idx).clone().requires_grad_()
                vv = Bt.V[d, k]
                q = pilot.raw(model, train, d, (vv * v3.VTH / st.v_max).float(), s)
                zero = torch.zeros_like(vv[:, None])
                pot = P.v5.decode(q[..., :3], s, Bt.PHI0[d, None], Bt.PHIL[d, None], vv[:, None], zero, zero, st)
                jn = q[..., 3].double()
                loss = 0.
            L = train.length[d].double()
            L = L[:, None] if L.dim() == 1 else L
            d1 = torch.autograd.grad(pot[0].sum(), s, create_graph=True)[0] / L
            d2 = torch.autograd.grad(d1.sum(), s, create_graph=True)[0] / L
            dj = torch.autograd.grad(jn.sum(), s, create_graph=True)[0] / L
            loss = loss + d2.square().mean() * 1e-12 + dj.square().mean()
            loss.backward()
        torch.cuda.synchronize()
        out[f"C_{name}"] = {"seconds_per_step": (time.time() - t0) / 3, "peak_GB": torch.cuda.max_memory_allocated() / 2 ** 30}
        print(f"{name}: {out[f'C_{name}']}", flush=True)
    (HERE / "resultados_verificar_200.json").write_text(json.dumps(out, indent=1) + "\n")
    print("VERIFICAR_200 DONE", flush=True)


if __name__ == "__main__":
    main()
