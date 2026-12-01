"""VMP23 offline evaluation (no training): node budget N, importance-sampling centre fraction,
deltapv-style derivative labels on the full 500-node grid.

T4 (labels): deltapv finite differences on the stored 500-node state.
  face slope   D_f(u) = (u_{f+1} - u_f) / h_f                       (deltapv poisson.py / current.py stencil)
  node slope   u'_i  = (h_{i-1} D_{i+1/2} + h_i D_{i-1/2}) / (h_{i-1} + h_i)   (centred on the variable)
  phi''_i      = (D_{i+1/2}(phi) - D_{i-1/2}(phi)) / ave_dx_i       (deltapv Poisson operator without eps)
  J_i (node)   = (J_{i-1/2} + J_{i+1/2}) / 2 ;  J'_i = (J_{i+1/2} - J_{i-1/2}) / ave_dx_i  (deltapv ddiff.py)
  Compared with the current SG-constitutive labels phi_n' = Jn_SG / (mu_n n_mid) (pilot.targets).
T3 (sampling): transition zone = nodes with |phi'_i| >= ALPHA max|phi'| (contiguous hull, junction inside);
  N nodes, fraction c in the zone and (1 - c)/2 on each side, evenly spaced in index, contacts and the two
  junction-adjacent nodes always kept. Reconstruction by PCHIP on each side of the junction; NRMSE =
  RMSE / std(channel over the state). Terminal current by trapezoid quadrature of G - R on the sampled
  nodes vs all 500, propagated to PCE with pce.jv_summary.
Writes resultados_N.json next to this file. Read-only on the data.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
PILOT = Path(os.environ.get("PILOT_DIR", HERE.parent / "VMP22_fisica_pareada"))
sys.path.insert(0, str(PILOT))
import pilot  # noqa: E402

v10, v6, v3, dd = pilot.v10, pilot.v6, pilot.v3, pilot.dd
from cpts import data_m  # noqa: E402

N_GRID = (40, 60, 80, 100, 125, 150, 200, 250, 300, 400)
CENTRE = (0.25, 0.5, 0.7)
ALPHAS = (0.01, 0.05)
ALPHA = 0.01
CHANNELS = ("phi", "phi_n", "phi_p", "Jn", "Jp", "d_phi", "d_phi_n", "d_phi_p", "dd_phi", "d_Jn", "d_Jp")


def per_node(a, n):
    """Material arrays are [M, 1] or [M, N]; return [M, n]-broadcastable."""
    return a if a.shape[-1] == 1 else a[..., :n]


def labels(data, d, k):
    """deltapv finite-difference labels on all 500 nodes (double, CPU numpy)."""
    B = data.B
    pot = B.POT[d, k].double()                      # [M, N, 3]
    x = B.XD[d].double()
    h = x.diff(dim=1)                               # [M, N-1]
    ave = (h[:, :-1] + h[:, 1:]) / 2                # [M, N-2]
    out = {}
    for i, name in enumerate(("phi", "phi_n", "phi_p")):
        u = pot[..., i]
        D = u.diff(dim=1) / h
        node = torch.empty_like(u)
        node[:, 1:-1] = (h[:, :-1] * D[:, 1:] + h[:, 1:] * D[:, :-1]) / (h[:, :-1] + h[:, 1:])
        # second-order one-sided ends
        node[:, 0] = D[:, 0] - h[:, 0] * (D[:, 1] - D[:, 0]) / (h[:, 0] + h[:, 1])
        node[:, -1] = D[:, -1] + h[:, -1] * (D[:, -1] - D[:, -2]) / (h[:, -1] + h[:, -2])
        out[name] = u
        out[f"d_{name}"] = node
        out[f"face_{name}"] = D
        if name == "phi":
            dd2 = torch.full_like(u, float("nan"))
            dd2[:, 1:-1] = (D[:, 1:] - D[:, :-1]) / ave
            out["dd_phi"] = dd2
    for name, J in (("Jn", B.JN[d, k].double()), ("Jp", B.JP[d, k].double())):
        node = torch.full((J.shape[0], J.shape[1] + 1), float("nan"), dtype=J.dtype, device=J.device)
        node[:, 1:-1] = (J[:, :-1] + J[:, 1:]) / 2
        node[:, 0], node[:, -1] = J[:, 0], J[:, -1]
        dJ = torch.full_like(node, float("nan"))
        dJ[:, 1:-1] = J.diff(dim=1) / ave
        out[name], out[f"d_{name}"] = node, dJ
    out["x"], out["h"] = x, h
    return out


def junction_nodes(data, d):
    """Last node left of s_j and first node right of it."""
    s, sj = data.B.S[d], data.sj[d][:, None]
    left = (s < sj).sum(1) - 1
    return left, left + 1


def zone_hull(dphi, jl, jr, alpha):
    """Contiguous node interval containing the junction where |phi'| >= alpha max|phi'|."""
    a = np.abs(dphi)
    keep = a >= alpha * np.nanmax(a)
    lo, hi = int(jl), int(jr)
    while lo > 0 and keep[lo - 1]:
        lo -= 1
    while hi < len(a) - 1 and keep[hi + 1]:
        hi += 1
    return lo, hi


def sample(n_total, lo, hi, jl, jr, c, size=500):
    """Indices: c*n in [lo, hi], (1-c)/2*n on each side, evenly spaced; contacts and junction nodes kept."""
    nc = int(round(c * n_total))
    ns = (n_total - nc) // 2
    parts = [np.linspace(lo, hi, max(nc, 2)),
             np.linspace(0, max(lo - 1, 0), max(ns, 1)),
             np.linspace(min(hi + 1, size - 1), size - 1, max(n_total - nc - ns, 1))]
    idx = np.unique(np.concatenate([np.round(p).astype(int) for p in parts] + [np.array([0, size - 1, jl, jr])]))
    return idx


def reconstruct(x, y, idx, jl, jr):
    """PCHIP on each side of the junction; y [N, C] with NaN allowed outside interior."""
    out = np.full_like(y, np.nan)
    for side, rng in (("L", np.arange(0, jl + 1)), ("R", np.arange(jr, len(x)))):
        si = idx[(idx >= rng[0]) & (idx <= rng[-1])]
        for c in range(y.shape[1]):
            ok = si[np.isfinite(y[si, c])]
            if len(ok) < 2:
                continue
            f = PchipInterpolator(x[ok], y[ok, c], extrapolate=True)
            out[rng, c] = f(x[rng])
    return out


def quad_T(x, f, idx):
    """Trapezoid over [x_0, x_{N-1}] on the sampled nodes (contacts are always sampled)."""
    sl = np.unique(np.concatenate([idx, [0, len(x) - 1]]))
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(f[sl], x[sl]))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    root = v10.fixed_root()
    refs_tr, rows = pilot.split_refs(root, "train")
    specs = data_m.xi_specs(rows)
    report = {"N_grid": N_GRID, "centre": CENTRE, "alpha": ALPHA, "splits": {}}
    for split in os.environ.get("SPLITS", "val,train").split(","):
        t0 = time.time()
        refs = refs_tr if split == "train" else pilot.split_refs(root, split)[0]
        data = pilot.load_data(refs, specs, device)
        B = data.B
        # ---------- T4 on the training window states ----------
        d, k = data.d, data.k
        L = labels(data, d, k)
        ref = data.reference
        jl, jr = junction_nodes(data, d)
        m, _, G = v6.cell(data, d)
        cmp = {}
        for i, name in ((1, "phi_n"), (2, "phi_p")):
            sg = ref.dpot[..., i].double()                       # SG-constitutive face label
            fd = L[f"face_{name}"]
            good = ref.good_faces
            scale = sg.abs().masked_fill(~good, 0).amax(1, keepdim=True)
            rel = ((fd - sg).abs() / scale)[good].cpu().numpy()
            cmp[name] = {q: float(np.quantile(rel, p)) for q, p in
                         (("median", .5), ("p95", .95), ("p99", .99), ("max", 1.))}
        # transport consistency of each label at nodes: |J - mu n u'| / max|J|
        pot = B.POT[d, k].double()
        n = dd.n_density(m, pot[..., 0], pot[..., 1])
        p = dd.p_density(m, pot[..., 0], pot[..., 2])
        inner = slice(1, -1)
        cons = {}
        for name, J, mob, dens, lab in (("n", L["Jn"], m.mn, n, "phi_n"), ("p", L["Jp"], m.mp, p, "phi_p")):
            sg_face = ref.dpot[..., 1 if name == "n" else 2].double()
            sg_node = (sg_face[:, :-1] + sg_face[:, 1:]) / 2
            mu = per_node(mob, pot.shape[1])
            mu = mu[:, inner] if mu.shape[-1] > 1 else mu
            for tag, slope in (("fd_node", L[f"d_{lab}"][:, inner]), ("sg_node", sg_node)):
                r = (J[:, inner] - mu * dens[:, inner] * slope).abs() / J[:, inner].abs().amax(1, keepdim=True)
                r = r[ref.good_inner].cpu().numpy()
                cons[f"{name}_{tag}"] = {"median": float(np.median(r)), "p95": float(np.quantile(r, .95)),
                                         "max": float(r.max())}
        # ---------- T3 representation on the window states ----------
        arr = {c: L[c].cpu().numpy() for c in CHANNELS}
        X = L["x"].cpu().numpy()
        JL, JR = jl.cpu().numpy(), jr.cpu().numpy()
        zones = {a: [] for a in ALPHAS}
        frac_var = {"phi_n": [], "phi_p": []}
        M = X.shape[0]
        hulls = []
        for s in range(M):
            for a in ALPHAS:
                lo, hi = zone_hull(arr["d_phi"][s], JL[s], JR[s], a)
                zones[a].append((hi - lo + 1) / 500)
                if a == ALPHA:
                    hulls.append((lo, hi))
            lo, hi = hulls[-1]
            for c in frac_var:
                tv = np.abs(np.diff(arr[c][s]))
                frac_var[c].append(float(tv[lo:hi].sum() / max(tv.sum(), 1e-300)))
        rec = {}
        configs = [("uniform", n_, None) for n_ in N_GRID] + [(f"c{c}", n_, c) for c in CENTRE for n_ in N_GRID]
        for tag, n_, c in configs:
            err = {ch: {"all": [], "zone": [], "sides": []} for ch in CHANNELS}
            counts = []
            for s in range(M):
                lo, hi = hulls[s]
                if c is None:
                    idx = np.unique(np.concatenate([np.round(np.linspace(0, 499, n_)).astype(int), [JL[s], JR[s]]]))
                else:
                    idx = sample(n_, lo, hi, JL[s], JR[s], c)
                counts.append(len(idx))
                Y = np.stack([arr[ch][s] for ch in CHANNELS], 1)
                Yh = reconstruct(X[s], Y, idx, JL[s], JR[s])
                zone = np.zeros(500, bool)
                zone[lo:hi + 1] = True
                for j, ch in enumerate(CHANNELS):
                    y, e = Y[:, j], Yh[:, j] - Y[:, j]
                    ok = np.isfinite(e)
                    ok[JL[s]:JR[s] + 1] &= ch in ("phi", "phi_n", "phi_p")   # skip the junction stencil for slopes
                    sd = np.nanstd(y[np.isfinite(y)]) or 1.0
                    for zname, mask in (("all", ok), ("zone", ok & zone), ("sides", ok & ~zone)):
                        if mask.any():
                            err[ch][zname].append(math.sqrt(np.mean(e[mask] ** 2)) / sd)
            rec[f"{tag}_N{n_}"] = {"tag": tag, "N": n_, "centre": c, "N_effective_mean": float(np.mean(counts)), "nrmse": {
                ch: {z: {"median": float(np.median(v)), "p95": float(np.quantile(v, .95))}
                     for z, v in zz.items() if v} for ch, zz in err.items()}}
            print(f"[{split}] {tag} N={n_} phi {rec[f'{tag}_N{n_}']['nrmse']['phi']['all']['median']:.2e} "
                  f"phi_n {rec[f'{tag}_N{n_}']['nrmse']['phi_n']['all']['median']:.2e} "
                  f"dd_phi {rec[f'{tag}_N{n_}']['nrmse']['dd_phi']['all']['median']:.2e}", flush=True)
        # ---------- T3 quadrature -> PCE on every valid voltage (val only, it is the cheap split) ----------
        pce_err = {}
        if split == "val":
            dv, kv = B.VM.nonzero(as_tuple=True)
            Lv = labels(data, dv, kv)
            mv, _, Gv = v6.cell(data, dv)
            pv = B.POT[dv, kv].double()
            R = dd.recombination(mv, dd.n_density(mv, pv[..., 0], pv[..., 1]), dd.p_density(mv, pv[..., 0], pv[..., 2]))
            f = ((Gv.double() if Gv.dim() == 2 else Gv.double().expand_as(R)) - R).cpu().numpy()
            Xv, dphi_v = Lv["x"].cpu().numpy(), Lv["d_phi"].cpu().numpy()
            jlv, jrv = (t.cpu().numpy() for t in junction_nodes(data, dv))
            jg = data.jgen[dv].double().cpu().numpy()
            dvn, kvn = dv.cpu().numpy(), kv.cpu().numpy()
            full = np.array([quad_T(Xv[s], f[s], np.arange(500)) for s in range(len(dvn))]) / jg
            hv = [zone_hull(dphi_v[s], jlv[s], jrv[s], ALPHA) for s in range(len(dvn))]

            def pce_of(T):
                out = []
                for dev in range(B.D):
                    sel = dvn == dev
                    order = np.argsort(kvn[sel])
                    J = (T[sel] * jg[sel])[order] * v3.J0
                    v = data.volts[dev, :data.count[dev]]
                    out.append(v3.pce.jv_summary(v, J, data.p_in[dev])["pce"])
                return np.array(out)

            p_full = pce_of(full)
            for tag, n_, c in configs:
                T = np.empty_like(full)
                for s in range(len(dvn)):
                    lo, hi = hv[s]
                    idx = (np.unique(np.concatenate([np.round(np.linspace(0, 499, n_)).astype(int), [jlv[s], jrv[s]]]))
                           if c is None else sample(n_, lo, hi, jlv[s], jrv[s], c))
                    T[s] = quad_T(Xv[s], f[s], idx) / jg[s]
                rel = np.abs(T / full - 1)
                dp = 100 * np.abs(pce_of(T) - p_full)
                pce_err[f"{tag}_N{n_}"] = {"T_rel_median": float(np.median(rel)), "T_rel_max": float(rel.max()),
                                           "PCE_abs_pp_mean": float(np.nanmean(dp)),
                                           "PCE_abs_pp_max": float(np.nanmax(dp))}
                print(f"[val PCE] {tag} N={n_} |dPCE| mean {np.nanmean(dp):.2e} max {np.nanmax(dp):.2e} pp", flush=True)
        h = L["h"]
        report["splits"][split] = {
            "devices": B.D, "window_states": M,
            "grid_uniformity_max_rel": float(((h - h.mean(1, keepdim=True)).abs() / h.mean(1, keepdim=True)).max()),
            "label_compare_fd_vs_sg_face": cmp, "transport_consistency": cons,
            "zone_width_fraction": {str(a): {"median": float(np.median(z)), "p05": float(np.quantile(z, .05)),
                                              "p95": float(np.quantile(z, .95))} for a, z in zones.items()},
            "zone_share_of_total_variation": {c: {"median": float(np.median(v)), "p05": float(np.quantile(v, .05))}
                                              for c, v in frac_var.items()},
            "reconstruction": rec, "quadrature_pce": pce_err, "seconds": time.time() - t0}
        (HERE / "resultados_N.json").write_text(json.dumps(report, indent=1) + "\n")
        print(f"[{split}] done in {time.time() - t0:.0f} s", flush=True)
        del data
    print("EVALUAR_N DONE", flush=True)


if __name__ == "__main__":
    main()
