"""Decoder of the device state from the raw network outputs (proposal r19: Eqs. 9, 20, 34, 44 and 45).

For a device at bias v (units of V_th), with contact potentials phi0, phiL and line(s) = phi0 + (phiL + v - phi0) s:

    phi   = line + A_phi 4 s (1 - s) q_phi
    phi_n = c_n (1 - s) + a sinh(sig_n Z_n tanh(s q_n / Z_n))
    phi_p = -v - c_p s + a sinh(sig_p b tanh((1 - s) q_p / b)),   b = asinh(max(v + c_p s, 1e-6) / a) / sig_p if
                                                                   (1 - s) q_p >= 0, else Z_p-   (so phi_p <= 0)
    J_n   = J_gen [ (F_L - s) / (F_L - F_0) T + (s - F_0)(F_L - s) u ],     J_p = J_gen T - J_n          (Eq. 45)
    T     = sum_i ave_dx_i (G_i - R_i) / J_gen   over the interior nodes of the predicted state     (Eqs. 20, 44)

The contact potentials (Eq. 9) hold by construction; c_n, c_p solve the majority Robin rows of deltapv at the
contacts for J_n(0) = J_p(L) = T J_gen (Eq. 34), with T taken first from the state decoded with c = 0 and then from
the state decoded with those c. a = 1 kT; A_phi, sig_n, sig_p, Z_n, Z_p- and v_max are statistics of the TRAIN
window states only (guide rule 13). Network outputs are float32; everything here is float64.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from . import dpv_discrete as dd
from .dpv_set import N, DeviceSet
from .scaling import Scales

__provenance__ = {
    "revision": "research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r20.md",
    "sections": ["10"],
    "equations": ["9", "20", "34", "44", "45"],
    "invariants": [
        "contact_potentials_hold_by_construction",
        "hole_quasi_fermi_potential_is_nonpositive",
        "robin_offsets_solve_the_majority_contact_rows",
        "minority_currents_vanish_at_the_contacts",
        "currents_sum_to_the_terminal_current",
        "terminal_current_is_the_generation_recombination_quadrature",
        "decoder_scales_are_train_window_statistics",
    ],
}

A_QF = 1.0                                    # kT, asinh scale of phi_n and phi_p + v
F0, FL = 0.5 / (N - 1), 1 - 0.5 / (N - 1)     # first and last face of dPV's uniform grid, in s
P_FLOOR = 1e-6
VTH = Scales().V_th


class DecoderScales:
    """Train-window statistics of the stored states that fix the decoder's output scales (guide rule 13)."""

    def __init__(self, train: DeviceSet):
        B = train.B
        ids = torch.arange(B.D, device=B.S.device)
        d, k = ids[:, None], train.idx[ids]
        s = B.S[ids][:, None, :]
        vd = B.V[d, k][..., None]
        line = B.PHI0[ids][:, None, None] + (B.PHIL[ids][:, None, None] + vd - B.PHI0[ids][:, None, None]) * s
        pot = B.POT[d, k]
        self.a = A_QF
        self.A_phi = float((pot[..., 0] - line).std())
        self.sig_n = float(torch.asinh(pot[..., 1] / A_QF).std())
        self.sig_p = float(torch.asinh((pot[..., 2] + vd) / A_QF).std())
        self.Zn = 1.1 * float((torch.asinh(pot[..., 1] / self.a) / self.sig_n).abs().max())
        self.Zp_neg = 1.1 * float(-(torch.asinh((pot[..., 2] + vd) / self.a) / self.sig_p).min())
        self.v_max = float(train.window_volts.max())
        if not all(math.isfinite(x) and x > 0 for x in self.as_dict().values()):
            raise ValueError(f"degenerate train decoder scales: {self.as_dict()}")

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("a", "A_phi", "sig_n", "sig_p", "Zn", "Zp_neg", "v_max")}


def decode(q, s, phi0, phiL, v, cn, cp, st):
    """phi, phi_n, phi_p (float64) from raw q = (q_phi, q_n, q_p) [..., 3]."""
    q_phi, q_n, q_p = q.double().unbind(-1)
    u = (1 - s) * q_p
    positive = torch.asinh((v + cp * s).clamp_min(P_FLOOR) / st.a) / st.sig_p
    bound = torch.where(u >= 0, positive, st.Zp_neg)
    z_phi, zn, zp = 4 * s * (1 - s) * q_phi, st.Zn * torch.tanh(s * q_n / st.Zn), bound * torch.tanh(u / bound)
    line = phi0 + (phiL + v - phi0) * s
    return [line + st.A_phi * z_phi,
            cn * (1 - s) + st.a * torch.sinh(st.sig_n * zn),
            -v - cp * s + st.a * torch.sinh(st.sig_p * zp)]


def robin_offsets(B, d, Jn0, JpL, v):
    """deltapv's majority Robin rows solved for the quasi-Fermi edge values, phi(0) = phi0, phi(L) = phiL + v:
    J_n(0) = S_nl (n0 - n_eq0) <=> c_n = log1p(J_n0 / (S_nl n_eq0)); J_p(L) = S_pr (p_L - p_eqL) <=> c_p likewise;
    c_p >= -v + 1e-6 keeps v + c_p s > 0 (inactive whenever the row is exact)."""
    neq0 = B.Nc[d] * torch.exp(B.Chi[d] + B.PHI0[d])
    peqL = B.Nv[d] * torch.exp(-B.Chi[d] - B.Eg[d] - B.PHIL[d])
    cn = torch.log1p((Jn0 / (B.Snl * neq0)).clamp_min(-0.999))
    cp = torch.log1p((JpL / (B.Spr * peqL)).clamp_min(-0.999))
    return cn, torch.maximum(cp, -v + P_FLOOR)


def terminal_current(data: DeviceSet, d, pot):
    """T = sum over interior nodes of ave_dx (G - R(pot)) / J_gen (Eq. 44)."""
    B = data.B
    m = data.material(d)
    XD = B.XD[d]
    dx = XD[:, 1:] - XD[:, :-1]
    ave = (dx[:, :-1] + dx[:, 1:]) / 2
    R = dd.recombination(m, dd.n_density(m, pot[0], pot[1]), dd.p_density(m, pot[0], pot[2]))
    return (ave * (B.G[d] - R)[:, 1:-1]).sum(-1) / data.jgen[d]


def context(model, data: DeviceSet, st: DecoderScales, d, k):
    """The decoded state of (device d, stored voltage k) on dPV's 500 nodes, with its contact offsets and T."""
    B = data.B
    v = B.V[d, k]
    vin = (v * VTH / st.v_max).float()
    s = B.S[d]
    q = model.raw_grid(s, data.x[d], vin)[..., :3]
    phi0, phiL, vv = B.PHI0[d, None], B.PHIL[d, None], v[:, None]
    zero = torch.zeros_like(vv)
    T0 = terminal_current(data, d, decode(q, s, phi0, phiL, vv, zero, zero, st))
    jg = data.jgen[d]
    cn, cp = robin_offsets(B, d, T0 * jg, T0 * jg, v)
    cn, cp = cn[:, None], cp[:, None]
    pot = decode(q, s, phi0, phiL, vv, cn, cp, st)
    T = terminal_current(data, d, pot)
    return SimpleNamespace(phi0=phi0, phiL=phiL, v=vv, vin=vin, cn=cn, cp=cp, pot=pot, T=T[:, None],
                           jg=jg[:, None], m=data.material(d), length=data.length[d])


def evaluate_at(model, data: DeviceSet, st: DecoderScales, d, s, ctx):
    """(phi, phi_n, phi_p), (J_n, J_p) at points s [M, S] of the states of `ctx` (currents in dPV units)."""
    q = model.raw_grid(s, data.x[d], ctx.vin)
    pot = decode(q[..., :3], s, ctx.phi0, ctx.phiL, ctx.v, ctx.cn, ctx.cp, st)
    jn = (FL - s) / (FL - F0) * ctx.T + (s - F0) * (FL - s) * q[..., 3].double()
    return pot, (jn * ctx.jg, (ctx.T - jn) * ctx.jg)


def fields_and_refs(model, data: DeviceSet, st: DecoderScales, d, k):
    """Predicted and stored (phi, phi_n, phi_p on nodes; J_n / J_gen, J_p / J_gen on faces) of states (d, k)."""
    B = data.B
    ctx = context(model, data, st, d, k)
    _, (jn, jp) = evaluate_at(model, data, st, d, data.sf[d].double(), ctx)
    jg = data.jgen[d].double()[:, None]
    pot = B.POT[d, k].double()
    pred = (ctx.pot[0], ctx.pot[1], ctx.pot[2], jn / jg, jp / jg)
    ref = (pot[..., 0], pot[..., 1], pot[..., 2], B.JN[d, k].double() / jg, B.JP[d, k].double() / jg)
    return ctx, pred, ref
