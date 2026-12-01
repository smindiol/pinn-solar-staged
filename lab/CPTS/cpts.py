"""CPTS — does evaluating the dPV physics at continuous points (between grid nodes) change the residuals?

Short paired test on THE fixed split (~/smindiola/data/base_fixed, 500 nodes, seed 42). One PINN
(x_hat, xi_hat, material, v) -> (phi, phi_n, phi_p) with the canonical deltapv physics (Auger included), the
E9f / m6c batch sizes (data: 64 devices x 64 nodes; physics: 16 devices x 32 stencils, all voltages) and
mini-batch Adam only (no L-BFGS). After a shared data-only pretraining, four arms train 300 epochs each:

  data  data term only (control)
  D     data + physics on 3-point stencils centred on dPV grid nodes (the discretisation the data satisfy)
  C     data + physics on 3-point stencils centred at CONTINUOUS points (uniform in s), same width h = 1/(N-1),
        same SG faces and the article's quadrature (midpoint rule, as deltapv: source at the centre x ave_dx)
  DC    half the stencils as D, half as C

The physics on a stencil (centre c, neighbours l, r) is deltapv's: Scharfetter-Gummel faces J(l,c), J(c,r),
cell continuity ddn = -R + G + (J_r - J_l)/ave_dx, ddp = R - G + (Jp_r - Jp_l)/ave_dx, Poisson with the
3-point flux, plus the four Robin contact rows; residuals scaled as dpv_discrete.scaled_residual_F.
Before training, the stencil code is checked against dpv_discrete.residual_F on stored data.

Evaluation (val split, all devices and voltages, after 300 epochs): on-grid residuals (every interior node),
off-grid residuals (stencils centred at the face midpoints), contact rows, total-current flatness, and the data
errors (potentials, face currents, terminal current). The question is the impact on the residuals.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

SOURCE = os.environ.get("STAGED_SRC", str(Path.home() / "smindiola" / "pinn-solar-staged" / "src"))
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from Staged_PINN_Solar import data_m, dpv_discrete as dd, network  # noqa: E402
from Staged_PINN_Solar.scaling import Scales  # noqa: E402

N = 500
N_DEV, NODES_DATA = 64, 64            # m6c data batch
N_DEV_PHYS, NODES_PHYS = 16, 32       # m6c physics batch
WIDTH, DEPTH = 256, 5                 # m6c network
PRE_EPOCHS, PRE_LR = 100, 1e-3
EPOCHS, LR, LR_MIN, CLIP = 300, 5e-4, 1e-5, 1.0
A_PHI, B_QF = 10.0, 10.0              # output scales of the ansatz (kT units)
MATERIALS = ("CdTe", "E1gen", "InP", "Si")
MAT_KEYS = ("Chi", "Eg", "Nc", "Nv", "mn", "mp", "eps", "tn", "tp", "Et", "Br", "Cn", "Cp")
F64 = torch.float64


@dataclass(frozen=True)
class FixedRef(data_m.DeviceRefM):
    @property
    def key(self) -> str:
        return self.uid


# ------------------------------------------------------------------ data
def load_split(root: Path, split: str, specs=None):
    path = root / f"base_fixed_{split}.h5"
    refs = []
    with h5py.File(path, "r") as f:
        for mat in f:
            for g in f[mat]:
                a = f[mat][g].attrs
                refs.append(FixedRef(g, mat, str(a["origin"]), path, int(a["n_voltajes"])))
        rows = [{name: float(f[r.uid].attrs[name]) for name, _ in data_m.XI_PARAMS} for r in refs]
    if specs is None:
        specs = data_m.xi_specs(rows)
    s = Scales()
    devs = []
    for r in refs:
        dev = data_m.load_device(r, specs)
        cell = dd.cell_from_device(dev, r.material, s)
        devs.append((r, dev, cell))
    return devs, specs


def pack(devs, device):
    s = Scales()
    D = len(devs)
    Vmax = max(len(dev.V) for _, dev, _ in devs)
    t = lambda a, dt=F64: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
    P = {k: np.zeros(D) for k in MAT_KEYS}
    S = np.zeros((D, N)); XD = np.zeros((D, N)); G = np.zeros((D, N)); ND = np.zeros((D, N))
    XI = np.zeros((D, len(devs[0][1].u) + len(MATERIALS)))
    V = np.zeros((D, Vmax)); VM = np.zeros((D, Vmax), dtype=bool)
    POT = np.zeros((D, Vmax, N, 3)); JN = np.zeros((D, Vmax, N - 1)); JP = np.zeros((D, Vmax, N - 1))
    JT = np.zeros((D, Vmax)); PHI0 = np.zeros(D); PHIL = np.zeros(D)
    for d, (r, dev, c) in enumerate(devs):
        for k in MAT_KEYS:
            arr = np.asarray(getattr(c, k))
            assert np.allclose(arr, arr[0]), (r.uid, k)
            P[k][d] = arr[0]
        S[d], XD[d], G[d], ND[d] = dev.x_hat, c.grid, c.G, c.Ndop
        XI[d, :len(dev.u)] = dev.u
        XI[d, len(dev.u) + MATERIALS.index(r.material)] = 1.0
        nv = len(dev.V)
        V[d, :nv] = np.asarray(dev.V) / s.V_th
        VM[d, :nv] = True
        POT[d, :nv] = np.stack([dev.phi, dev.phi_n, dev.phi_p], -1)
        JN[d, :nv], JP[d, :nv] = dev.J_n, dev.J_p
        JT[d, :nv] = dev.J
        p0, pL = dd.boundary_phi(c)
        PHI0[d], PHIL[d] = float(p0), float(pL)
    c0 = devs[0][2]
    out = SimpleNamespace(D=D, Vmax=Vmax, S=t(S), XD=t(XD), G=t(G), ND=t(ND), XI=t(XI), V=t(V),
                          VM=torch.as_tensor(VM, device=device), POT=t(POT), JN=t(JN), JP=t(JP), JT=t(JT),
                          PHI0=t(PHI0), PHIL=t(PHIL), uids=[r.uid for r, _, _ in devs],
                          Snl=c0.Snl, Snr=c0.Snr, Spl=c0.Spl, Spr=c0.Spr)
    for k in MAT_KEYS:
        setattr(out, k, t(P[k]))
    out.GMAX = out.G.abs().amax(-1).clamp_min(1e-300)
    out.JREF = (out.JN.abs() + out.JP.abs()).amax(-1).clamp_min(1e-300)
    out.VHAT = out.V / out.V.abs().max()
    return out


# ------------------------------------------------------------------ model
class Net(torch.nn.Module):
    def __init__(self, n_xi, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.mlp = network._mlp(1 + n_xi + 1, 3, WIDTH, DEPTH).float()   # the package defaults to float64

    def forward(self, B, d, vi, s):
        """Potentials at positions s [M] for (device d [M], voltage index vi [M]); float32 net, float64 out."""
        v = B.V[d, vi]
        z = torch.cat([s[:, None], B.XI[d], B.VHAT[d, vi][:, None]], 1).float()
        o = self.mlp(z).double()
        line = B.PHI0[d] + (B.PHIL[d] + v - B.PHI0[d]) * s
        phi = line + s * (1 - s) * A_PHI * o[:, 0]
        phi_n = -v * s + B_QF * o[:, 1]
        phi_p = -v * s + B_QF * o[:, 2]
        return phi, phi_n, phi_p


def baseline(B, d, vi, s):
    v = B.V[d, vi]
    line = B.PHI0[d] + (B.PHIL[d] + v - B.PHI0[d]) * s
    return line, -v * s, -v * s


# ------------------------------------------------------------------ physics on a 3-point stencil (deltapv)
def matns(B, d):
    return SimpleNamespace(**{k: getattr(B, k)[d] for k in MAT_KEYS})


def face_n(m, phi_a, phin_a, phi_b, phin_b, dx):
    psi_a, psi_b = m.Chi + torch.log(m.Nc) + phi_a, m.Chi + torch.log(m.Nc) + phi_b
    fm = torch.exp(phin_a) * torch.expm1(phin_b - phin_a)
    return m.mn * dd._bernoulli_q(psi_a, psi_b, +1) * fm / dx


def face_p(m, phi_a, phip_a, phi_b, phip_b, dx):
    psi_a = m.Chi + m.Eg - torch.log(m.Nv) + phi_a
    psi_b = m.Chi + m.Eg - torch.log(m.Nv) + phi_b
    fm = torch.exp(-phip_a) * torch.expm1(-(phip_b - phip_a))
    return m.mp * dd._bernoulli_q(psi_a, psi_b, -1) * fm / dx


def stencil_residual(B, d, l, c, r, xs, G_c, Nd_c):
    """deltapv's interior rows at centre c from potentials at l, c, r (tuples (phi, phi_n, phi_p)) and positions
    xs = (x_l, x_c, x_r) in L_D units; returns scaled (ddn, ddp, pois)."""
    m = matns(B, d)
    dxl, dxr = xs[1] - xs[0], xs[2] - xs[1]
    ave = (dxl + dxr) / 2
    Jl = face_n(m, l[0], l[1], c[0], c[1], dxl)
    Jr = face_n(m, c[0], c[1], r[0], r[1], dxr)
    Pl = face_p(m, l[0], l[2], c[0], c[2], dxl)
    Pr = face_p(m, c[0], c[2], r[0], r[2], dxr)
    n = dd.n_density(m, c[0], c[1])
    p = dd.p_density(m, c[0], c[2])
    R = dd.recombination(m, n, p)
    ddn = -R + G_c + (Jr - Jl) / ave
    ddp = R - G_c + (Pr - Pl) / ave
    pois = (m.eps * (c[0] - l[0]) / dxl - m.eps * (r[0] - c[0]) / dxr) / ave - (p - n + Nd_c)
    qs = torch.maximum(torch.maximum(n, p), Nd_c.abs()).detach()
    return ddn / B.GMAX[d], ddp / B.GMAX[d], pois / qs


def interp(arr_d, s):
    """Linear interpolation of per-device node arrays [M, N] at s [M] (uniform grid)."""
    t = s * (N - 1)
    i0 = t.floor().long().clamp(0, N - 2)
    w = t - i0
    return arr_d.gather(1, i0[:, None])[:, 0] * (1 - w) + arr_d.gather(1, (i0 + 1)[:, None])[:, 0] * w


def nearest(arr_d, s):
    i = (s * (N - 1)).round().long().clamp(0, N - 1)
    return arr_d.gather(1, i[:, None])[:, 0]


def physics_points(B, d, vi, mode, rng_t):
    """Stencil centres: 'D' interior grid nodes, 'C' continuous s in [h, 1 - h]."""
    M = d.numel()
    h = torch.full((M,), 1.0 / (N - 1), dtype=F64, device=d.device)
    if mode == "D":
        i = torch.randint(1, N - 1, (M,), generator=rng_t, device=d.device)
        sc = B.S[d, i]
        Gc, Ndc = B.G[d, i], B.ND[d, i]
    else:
        sc = h + (1 - 2 * h) * torch.rand(M, generator=rng_t, device=d.device, dtype=F64)
        Gc, Ndc = interp(B.G[d], sc), nearest(B.ND[d], sc)
    return sc, h, Gc, Ndc


def stencil_eval(model_or_ref, B, d, vi, sc, h, Gc, Ndc):
    delta = B.S[d, -1] / B.XD[d, -1]          # = L_D / L  (s = delta * x_debye)
    pts = [sc - h, sc, sc + h]
    vals = [model_or_ref(B, d, vi, s) for s in pts]
    xs = [s / delta for s in pts]
    return stencil_residual(B, d, vals[0], vals[1], vals[2], xs, Gc, Ndc)


def contact_rows(model, B, d, vi):
    """The four Robin rows (deltapv bcond) from the first and last faces of the dPV grid, scaled by JREF."""
    m = matns(B, d)
    s = B.S[d]
    pots = [model(B, d, vi, s[:, k]) for k in (0, 1, N - 2, N - 1)]
    dx0, dxL = B.XD[d, 1] - B.XD[d, 0], B.XD[d, -1] - B.XD[d, -2]
    Jn0 = face_n(m, pots[0][0], pots[0][1], pots[1][0], pots[1][1], dx0)
    Jp0 = face_p(m, pots[0][0], pots[0][2], pots[1][0], pots[1][2], dx0)
    JnL = face_n(m, pots[2][0], pots[2][1], pots[3][0], pots[3][1], dxL)
    JpL = face_p(m, pots[2][0], pots[2][2], pots[3][0], pots[3][2], dxL)
    n0, p0 = dd.n_density(m, pots[0][0], pots[0][1]), dd.p_density(m, pots[0][0], pots[0][2])
    nL, pL = dd.n_density(m, pots[3][0], pots[3][1]), dd.p_density(m, pots[3][0], pots[3][2])
    neq0 = m.Nc * torch.exp(m.Chi + B.PHI0[d])
    peq0 = m.Nv * torch.exp(-m.Chi - m.Eg - B.PHI0[d])
    neqL = m.Nc * torch.exp(m.Chi + B.PHIL[d])
    peqL = m.Nv * torch.exp(-m.Chi - m.Eg - B.PHIL[d])
    J = B.JREF[d, vi]
    return torch.stack([(Jn0 - B.Snl * (n0 - neq0)) / J, (Jp0 + B.Spl * (p0 - peq0)) / J,
                        (JnL + B.Snr * (nL - neqL)) / J, (JpL - B.Spr * (pL - peqL)) / J], -1)


def stored_potentials(B):
    def f(B_, d, vi, s):
        return tuple(interp(B_.POT[d, vi, :, k], s) for k in range(3))
    return f


# ------------------------------------------------------------------ batches and losses
def all_voltages(B, devs):
    d = devs[:, None].expand(-1, B.Vmax)
    vi = torch.arange(B.Vmax, device=devs.device)[None].expand(devs.numel(), -1)
    keep = B.VM[d, vi]
    return d[keep], vi[keep]


def data_loss(model, B, devs, sig, rng_t):
    d, vi = all_voltages(B, devs)
    d = d.repeat_interleave(NODES_DATA)
    vi = vi.repeat_interleave(NODES_DATA)
    i = torch.randint(0, N, (d.numel(),), generator=rng_t, device=d.device)
    s = B.S[d, i]
    out = model(B, d, vi, s)
    loss = 0.0
    for k in range(3):
        loss = loss + (((out[k] - B.POT[d, vi, i, k]) / sig[k]) ** 2).mean()
    return loss


def physics_loss(model, B, devs, mode, rng_t):
    d, vi = all_voltages(B, devs)
    d = d.repeat_interleave(NODES_PHYS)
    vi = vi.repeat_interleave(NODES_PHYS)
    if mode == "DC":
        half = d.numel() // 2
        parts = [(d[:half], vi[:half], "D"), (d[half:], vi[half:], "C")]
    else:
        parts = [(d, vi, mode)]
    # Robust (Cauchy) penalty log(1 + r^2), identical for every arm: the scaled dPV residuals of a network span
    # ~30 orders of magnitude through the exponentials, so a plain square lets a few points set lambda (smoke:
    # lambda once = 1e-30). For |r| << 1 it equals r^2.
    acc, cnt = 0.0, 0
    for dd_, vv, md in parts:
        sc, h, Gc, Ndc = physics_points(B, dd_, vv, md, rng_t)
        r = stencil_eval(model, B, dd_, vv, sc, h, Gc, Ndc)
        acc = acc + sum(torch.log1p(x ** 2).sum() for x in r)
        cnt += 3 * dd_.numel()
    d1, v1 = all_voltages(B, devs)
    cr = contact_rows(model, B, d1, v1)
    return acc / cnt + torch.log1p(cr ** 2).mean()


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(model, B, chunk=8):
    s = Scales()
    stats = {k: [] for k in ("grid_ddn", "grid_ddp", "grid_pois", "off_ddn", "off_ddp", "off_pois", "contacts",
                             "flat", "err_phi", "err_phin", "err_phip", "err_Jn", "err_Jp", "err_Jterm")}
    for d0 in range(0, B.D, chunk):
        devs = torch.arange(d0, min(d0 + chunk, B.D), device=B.S.device)
        d, vi = all_voltages(B, devs)
        M = d.numel()
        # on-grid: centres at every interior node
        idx = torch.arange(1, N - 1, device=d.device)
        dg = d.repeat_interleave(N - 2)
        vg = vi.repeat_interleave(N - 2)
        ig = idx.repeat(M)
        sc = B.S[dg, ig]
        h = torch.full_like(sc, 1.0 / (N - 1))
        r = stencil_eval(model, B, dg, vg, sc, h, B.G[dg, ig], B.ND[dg, ig])
        for k, x in zip(("grid_ddn", "grid_ddp", "grid_pois"), r):
            stats[k].append(x.abs().cpu())
        # off-grid: centres at face midpoints
        sm = (B.S[dg, ig] + B.S[dg, ig + 1]) / 2
        keep = sm < 1 - 1.0 / (N - 1)
        dg2, vg2, sm = dg[keep], vg[keep], sm[keep]
        r = stencil_eval(model, B, dg2, vg2, sm, torch.full_like(sm, 1.0 / (N - 1)),
                         interp(B.G[dg2], sm), nearest(B.ND[dg2], sm))
        for k, x in zip(("off_ddn", "off_ddp", "off_pois"), r):
            stats[k].append(x.abs().cpu())
        stats["contacts"].append(contact_rows(model, B, d, vi).abs().cpu().ravel())
        # full-grid potentials, faces, data errors
        sfull = B.S[d]                                            # [M, N]
        dm = d[:, None].expand(-1, N).reshape(-1)
        vm = vi[:, None].expand(-1, N).reshape(-1)
        phi, pn, pp = (x.reshape(M, N) for x in model(B, dm, vm, sfull.reshape(-1)))
        m = SimpleNamespace(**{k: getattr(B, k)[d][:, None] for k in MAT_KEYS})
        dx = (B.XD[d, 1:] - B.XD[d, :-1])
        Jn = face_n(m, phi[:, :-1], pn[:, :-1], phi[:, 1:], pn[:, 1:], dx)
        Jp = face_p(m, phi[:, :-1], pp[:, :-1], phi[:, 1:], pp[:, 1:], dx)
        Jref = B.JREF[d, vi][:, None]
        Jt = Jn + Jp
        stats["flat"].append(((Jt.amax(1) - Jt.amin(1)) / Jref[:, 0]).cpu())
        for k, (a, b) in zip(("err_phi", "err_phin", "err_phip"), ((phi, B.POT[d, vi, :, 0]),
                                                                  (pn, B.POT[d, vi, :, 1]),
                                                                  (pp, B.POT[d, vi, :, 2]))):
            stats[k].append((a - b).abs().cpu().ravel())
        stats["err_Jn"].append(((Jn - B.JN[d, vi]).abs() / Jref).cpu().ravel())
        stats["err_Jp"].append(((Jp - B.JP[d, vi]).abs() / Jref).cpu().ravel())
        Jterm = s.J0 * Jt.mean(1)
        stats["err_Jterm"].append(((Jterm - B.JT[d, vi]).abs() / (s.J0 * Jref[:, 0])).cpu())
    out = {}
    for k, v in stats.items():
        a = torch.cat(v).double().numpy()
        a = a[np.isfinite(a)]
        out[k] = {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                  "rms": float(np.sqrt(np.mean(a ** 2))), "n": int(a.size)}
    return out


# ------------------------------------------------------------------ training
def run_phase(model, B, epochs, lr, sig, mode, seed, lam, log, tag, val=None, log_every=500):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    per_epoch = math.ceil(B.D / N_DEV)
    steps = epochs * per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=LR_MIN)
    g = torch.Generator(device=B.S.device).manual_seed(seed)
    gp = torch.Generator(device=B.S.device).manual_seed(seed + 1000)
    order = torch.empty(0, dtype=torch.long, device=B.S.device)
    t0 = time.time()
    for step in range(steps):
        if order.numel() < N_DEV:
            order = torch.cat([order, torch.randperm(B.D, generator=g, device=B.S.device)])
        devs, order = order[:N_DEV], order[N_DEV:]
        Ld = data_loss(model, B, devs, sig, g)
        loss = Ld
        Lp = torch.zeros((), dtype=F64)
        if mode != "data":
            pdev = devs[:N_DEV_PHYS]
            Lp = physics_loss(model, B, pdev, mode, gp)
            if lam[0] is None:
                lam[0] = float(Ld.detach() / Lp.detach().clamp_min(1e-300))
                log(f"[{tag}] lambda once = {lam[0]:.3e}")
            loss = Ld + lam[0] * Lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        sched.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{tag}: nonfinite loss at step {step}")
        if step % log_every == 0 or step == steps - 1:
            msg = f"[{tag}] step {step}/{steps} data {float(Ld.detach()):.3e} phys {float(Lp.detach()):.3e} {time.time() - t0:.0f}s"
            if val is not None and step % (log_every * 5) == 0:
                ev = evaluate(model, val)
                msg += f" | val grid_ddn med {ev['grid_ddn']['median']:.2e} off_ddn med {ev['off_ddn']['median']:.2e}"
            log(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("DPV_BASE_FIXED",
                                                                     str(Path.home() / "smindiola/data/base_fixed"))))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--arms", nargs="+", default=["data", "D", "C", "DC"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    logf = open(a.out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    tr_devs, specs = load_split(a.data, "train")
    va_devs, _ = load_split(a.data, "val", specs)
    if a.smoke:
        tr_devs, va_devs = tr_devs[:80], va_devs[:8]
    T, Vb = pack(tr_devs, dev), pack(va_devs, dev)
    log(f"train {T.D} devices, val {Vb.D}, Vmax {T.Vmax}, device {dev}")

    # 0. stencil code == canonical dpv_discrete on stored data (both grid centres)
    ref = stored_potentials(T)
    d = torch.arange(min(T.D, 32), device=dev)
    dg, vg = all_voltages(T, d)
    i = torch.randint(1, N - 1, (dg.numel(),), device=dev)
    r = stencil_eval(ref, T, dg, vg, T.S[dg, i], torch.full((dg.numel(),), 1.0 / (N - 1), dtype=F64, device=dev),
                     T.G[dg, i], T.ND[dg, i])
    chk = {k: float(torch.quantile(x.abs(), 0.95)) for k, x in zip(("ddn", "ddp", "pois"), r)}
    log(f"stencil-vs-dPV check on stored data (p95 scaled residual): {chk}")
    assert max(chk.values()) < 1e-3, "stencil physics does not reproduce dPV on stored data"
    floor = evaluate(lambda B_, d_, v_, s_: ref(B_, d_, v_, s_), Vb)
    log("stored-data floor on val: " + json.dumps({k: v["median"] for k, v in floor.items()}))

    sig = []
    with torch.no_grad():
        dall, vall = all_voltages(T, torch.arange(T.D, device=dev))
        base = baseline(T, dall[:, None].expand(-1, N).reshape(-1), vall[:, None].expand(-1, N).reshape(-1),
                        T.S[dall].reshape(-1))
        for k in range(3):
            sig.append(float((T.POT[dall, vall, :, k].reshape(-1) - base[k]).std()) + 1e-6)
    log(f"target scales sigma = {sig}")

    pre_epochs = 1 if a.smoke else PRE_EPOCHS
    epochs = 1 if a.smoke else EPOCHS
    results = {"floor_val": floor, "config": {"N_DEV": N_DEV, "NODES_DATA": NODES_DATA, "N_DEV_PHYS": N_DEV_PHYS,
                                              "NODES_PHYS": NODES_PHYS, "WIDTH": WIDTH, "DEPTH": DEPTH,
                                              "PRE_EPOCHS": pre_epochs, "EPOCHS": epochs, "LR": LR,
                                              "split_sha256": h5py.File(a.data / "base_fixed_train.h5", "r")
                                              .attrs["split_sha256"]}, "runs": {}}
    for seed in a.seeds:
        pre = Net(T.XI.shape[1], seed).to(dev)
        run_phase(pre, T, pre_epochs, PRE_LR, sig, "data", seed, [None], log, f"pre s{seed}")
        state = {k: v.clone() for k, v in pre.state_dict().items()}
        for arm in a.arms:
            model = Net(T.XI.shape[1], seed).to(dev)
            model.load_state_dict(state)
            run_phase(model, T, epochs, LR, sig, arm, seed + 17, [None], log, f"{arm} s{seed}", val=Vb)
            ev = evaluate(model, Vb)
            results["runs"][f"{arm}_s{seed}"] = ev
            log(f"[{arm} s{seed}] FINAL " + json.dumps({k: v["median"] for k, v in ev.items()}))
            (a.out / "results.json").write_text(json.dumps(results, indent=1))
    log("CPTS DONE")


if __name__ == "__main__":
    main()
