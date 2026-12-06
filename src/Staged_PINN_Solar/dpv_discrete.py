"""Canonical discrete drift-diffusion system of deltapv (dPV), the one the reference data solve.

This module is the single source of truth for the physics every residual, metric and data check must use.
It transcribes deltapv (github.com/romanodev/deltapv, master) term by term:

  physics.py   n = Nc exp(Chi + phi + phi_n),  p = Nv exp(-Chi - Eg - phi - phi_p),  ni = sqrt(Nc Nv) exp(-Eg/2)
  recomb.py    R = SRH + radiative + Auger
  current.py   Jn, Jp: Scharfetter-Gummel currents on the N-1 faces (Taylor branch for |dpsi| < 1e-5)
  ddiff.py     ddn = -R + G + diff(Jn)/ave_dgrid,   ddp = R - G + diff(Jp)/ave_dgrid      (N-2 interior nodes)
  poisson.py   pois = (ave_eps dphi/dgrid |_{i-1/2} - ave_eps dphi/dgrid |_{i+1/2}) / ave_dgrid - charge
  bcond.py     phi(0) = phi0, phi(L) = phiL_eq + v  (the applied voltage is added at x = L, v = V / V_th);
               Jn(0) - Snl (n0 - neq0) = 0,  Jn(L) + Snr (nL - neqL) = 0,
               Jp(0) + Spl (p0 - peq0) = 0,  Jp(L) - Spr (pL - peqL) = 0
  current.py   terminal current = mean over faces of (Jn + Jp), times J0 for A/cm^2

Everything is in deltapv's dimensionless units (grid in L_D, energies in kT/q, densities in 1e19 cm^-3,
mobilities in 1 cm^2/(V s)); `Staged_PINN_Solar.scaling.Scales` holds the same scales.
The potentials are the stored dPV ones; note the sign convention: phi_n here is +E_Fn (n grows with phi_n).

Backend-neutral: every function accepts numpy arrays or torch tensors with any leading batch shape [..., N],
so the same code is the numpy reference and a differentiable PINN loss. Verified against all 2024 base-B
devices (analysis/nightlab/dpv_F, 2026-11-18): SG faces p95 4e-10, Poisson 7e-10, boundary conditions exact.
See docs/dpv-canonical.md for the rules that use this module.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

try:
    import torch
except ImportError:  # numpy-only environments
    torch = None

__provenance__ = {
    "revision": "research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r19.md",
    "sections": ["3", "10", "11"],
    "equations": ["4", "8"],
    "invariants": [
        "numpy_and_torch_give_the_same_F",
        "bernoulli_factor_is_continuous_across_the_taylor_switch",
        "torch_gradient_is_finite_through_the_sg_currents",
        "sg_faces_reproduce_the_stored_dpv_currents",
        "voltage_is_added_at_x_equal_L_and_terminal_current_matches",
        "convergence_mask_keeps_almost_every_stored_cell",
    ],
    "source": "deltapv master: physics.py, recomb.py, current.py, ddiff.py, poisson.py, bcond.py, residual.py",
    "validation": "analysis/nightlab/dpv_F/validate_dpv_F.py on 2024 base-B devices, 2026-11-18",
    "guide": "docs/dpv-canonical.md",
}

#: Auger coefficients (Cn, Cp) in cm^6/s per base-B material; the same table m6c.py and the R0 cache use.
AUGER_COEFF_CM6_S = {"InP": (9e-31, 9e-31), "Si": (1.1e-30, 3e-31), "CdTe": (0.0, 0.0), "E1gen": (0.0, 0.0)}

#: deltapv's switch to the Taylor branch of the Bernoulli factor.
TAYLOR = 1e-5

#: Convergence thresholds of the mask (relative, see `convergence_mask`).
CONTINUITY_TOL = 1e-3   # |ddn|, |ddp| / max|G|  (R0 pre-registered floor)
POISSON_TOL = 1e-6      # |pois| / max(n, p, |Ndop|)
SPREAD_TOL = 1e-3       # (max - min) of Jn + Jp over faces / max(|Jn| + |Jp|)
ROBIN_TOL = 1e-3        # contact residual / max(|Jn| + |Jp|)


# ------------------------------------------------------------------ backend helpers
def _is_t(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _exp(x):
    return torch.exp(x) if _is_t(x) else np.exp(x)


def _expm1(x):
    return torch.expm1(x) if _is_t(x) else np.expm1(x)


def _log(x):
    return torch.log(x) if _is_t(x) else np.log(x)


def _abs(x):
    return torch.abs(x) if _is_t(x) else np.abs(x)


def _where(c, a, b):
    return torch.where(c, a, b) if _is_t(c) else np.where(c, a, b)


def _clip(x, lo, hi):
    return torch.clamp(x, lo, hi) if _is_t(x) else np.clip(x, lo, hi)


def _full_like(x, v):
    return torch.full_like(x, v) if _is_t(x) else np.full_like(x, v)


def _diff(x):
    return x[..., 1:] - x[..., :-1]


def _as(ref, a):
    """`a` on the backend, dtype and device of `ref`."""
    if _is_t(ref):
        return torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
    return np.asarray(a, dtype=np.float64)


# ------------------------------------------------------------------ the cell
@dataclass
class Cell:
    """One device in deltapv's dimensionless units; per-node arrays have shape [N]."""

    grid: np.ndarray     # node positions in L_D units
    Chi: np.ndarray
    Eg: np.ndarray
    Nc: np.ndarray
    Nv: np.ndarray
    mn: np.ndarray
    mp: np.ndarray
    eps: np.ndarray
    Ndop: np.ndarray     # Nd - Na (positive n-type)
    tn: np.ndarray
    tp: np.ndarray
    Et: np.ndarray
    Br: np.ndarray
    Cn: np.ndarray
    Cp: np.ndarray
    G: np.ndarray
    Snl: float
    Snr: float
    Spl: float
    Spr: float

    @property
    def dgrid(self):
        return _diff(self.grid)

    def to(self, ref) -> "Cell":
        """The same cell on the backend / dtype / device of `ref`."""
        kw = {}
        for f in fields(self):
            v = getattr(self, f.name)
            kw[f.name] = v if isinstance(v, float) else _as(ref, v)
        return Cell(**kw)


def cell_from_device(dev, material: str, scales=None) -> Cell:
    """Build the deltapv cell of a loaded base-B device (`dpv_device.Device`) without re-deriving units."""
    from . import dpv_device as data
    from .scaling import Scales

    scales = scales or Scales()
    m = data.device_material(dev, scales)
    c = data.device_contacts(scales)
    N = len(dev.x_debye)
    cn, cp = (np.asarray(AUGER_COEFF_CM6_S[material]) * scales.t0 * scales.C0 ** 2)
    full = lambda v: np.full(N, float(v))
    return Cell(grid=np.asarray(dev.x_debye, dtype=np.float64), Chi=m.chi, Eg=m.Eg, Nc=m.Nc, Nv=m.Nv,
                mn=m.mu_n, mp=m.mu_p, eps=m.eps_r, Ndop=m.Ndop, tn=m.tau_n, tp=m.tau_p, Et=m.Et, Br=m.Br,
                Cn=full(cn), Cp=full(cp), G=np.asarray(dev.G, dtype=np.float64),
                Snl=c.S_n0, Snr=c.S_n1, Spl=c.S_p0, Spr=c.S_p1)


# ------------------------------------------------------------------ physics.py / recomb.py
def n_density(cell: Cell, phi, phi_n):
    return cell.Nc * _exp(cell.Chi + phi_n + phi)


def p_density(cell: Cell, phi, phi_p):
    return cell.Nv * _exp(-cell.Chi - cell.Eg - phi_p - phi)


def ni(cell: Cell):
    return (cell.Nc * cell.Nv) ** 0.5 * _exp(-cell.Eg / 2)


def recombination(cell: Cell, n, p):
    """SRH + radiative + Auger (recomb.all_recomb)."""
    _ni = ni(cell)
    excess = n * p - _ni ** 2
    srh = excess / (cell.tp * (_ni * _exp(cell.Et) + n) + cell.tn * (_ni * _exp(-cell.Et) + p))
    return srh + cell.Br * excess + (cell.Cn * n + cell.Cp * p) * excess


# ------------------------------------------------------------------ current.py
def _bernoulli_q(psi0, psi1, sign):
    """exp(sign psi0) D / (exp(sign D) - 1) with D = psi0 - psi1, deltapv's Taylor branch for |D| < 1e-5."""
    D = psi0 - psi1
    small = _abs(D) < TAYLOR
    Dn = _where(small, _full_like(D, TAYLOR), D)
    Dt = _clip(D, -TAYLOR, TAYLOR)
    if sign > 0:
        taylor = _exp(psi0) / (1 + Dt / 2 + Dt ** 2 / 6)
        exact = _exp(psi0) * Dn / _expm1(Dn)
    else:
        taylor = _exp(-psi0) / (-1 + Dt / 2 - Dt ** 2 / 6)
        exact = _exp(-psi0) * Dn / _expm1(-Dn)
    return _where(small, taylor, exact)


def Jn_faces(cell: Cell, phi, phi_n):
    """Electron SG current on the N-1 faces (face i between nodes i and i+1)."""
    psi = cell.Chi + _log(cell.Nc) + phi
    fm = _exp(phi_n[..., 1:]) - _exp(phi_n[..., :-1])
    return cell.mn[:-1] * _bernoulli_q(psi[..., :-1], psi[..., 1:], +1) * fm / cell.dgrid


def Jp_faces(cell: Cell, phi, phi_p):
    """Hole SG current on the N-1 faces."""
    psi = cell.Chi + cell.Eg - _log(cell.Nv) + phi
    fm = _exp(-phi_p[..., 1:]) - _exp(-phi_p[..., :-1])
    return cell.mp[:-1] * _bernoulli_q(psi[..., :-1], psi[..., 1:], -1) * fm / cell.dgrid


def terminal_current(cell: Cell, phi, phi_n, phi_p):
    """deltapv total_current: mean over faces of Jn + Jp (dimensionless; times Scales().J0 for A/cm^2)."""
    return (Jn_faces(cell, phi, phi_n) + Jp_faces(cell, phi, phi_p)).mean(-1)


# ------------------------------------------------------------------ bcond.py
def boundary_phi(cell: Cell):
    """Ohmic equilibrium potentials at x = 0 and x = L (bcond.boundary_phi, no Schottky metals in base B)."""
    def ohm(i):
        if float(cell.Ndop[i]) > 0:
            return -cell.Chi[i] + _log(_abs(cell.Ndop[i] / cell.Nc[i]))
        return -cell.Chi[i] - cell.Eg[i] - _log(_abs(-cell.Ndop[i] / cell.Nv[i]))
    return ohm(0), ohm(-1)


def contact_residuals(cell: Cell, phi, phi_n, phi_p, v):
    """The six boundary rows of F, in deltapv's order [phin0, phip0, phi0, phinL, phipL, phiL] (last axis)."""
    phi0, phiLeq = boundary_phi(cell)
    n, p = n_density(cell, phi, phi_n), p_density(cell, phi, phi_p)
    Jn, Jp = Jn_faces(cell, phi, phi_n), Jp_faces(cell, phi, phi_p)
    neq0 = cell.Nc[0] * _exp(cell.Chi[0] + phi0)
    neqL = cell.Nc[-1] * _exp(cell.Chi[-1] + phiLeq)
    peq0 = cell.Nv[0] * _exp(-cell.Chi[0] - cell.Eg[0] - phi0)
    peqL = cell.Nv[-1] * _exp(-cell.Chi[-1] - cell.Eg[-1] - phiLeq)
    rows = [Jn[..., 0] - cell.Snl * (n[..., 0] - neq0),
            Jp[..., 0] + cell.Spl * (p[..., 0] - peq0),
            phi[..., 0] - phi0,
            Jn[..., -1] + cell.Snr * (n[..., -1] - neqL),
            Jp[..., -1] - cell.Spr * (p[..., -1] - peqL),
            phi[..., -1] - (phiLeq + v)]
    return torch.stack(rows, -1) if _is_t(phi) else np.stack(rows, -1)


# ------------------------------------------------------------------ ddiff.py / poisson.py
def interior_residuals(cell: Cell, phi, phi_n, phi_p):
    """(ddn, ddp, pois) at the N-2 interior nodes, exactly as deltapv's F."""
    n, p = n_density(cell, phi, phi_n), p_density(cell, phi, phi_p)
    R = recombination(cell, n, p)
    dg = cell.dgrid
    ave_dgrid = (dg[:-1] + dg[1:]) / 2
    ave_eps = (cell.eps[1:] + cell.eps[:-1]) / 2
    Jn, Jp = Jn_faces(cell, phi, phi_n), Jp_faces(cell, phi, phi_p)
    ddn = -R[..., 1:-1] + cell.G[1:-1] + _diff(Jn) / ave_dgrid
    ddp = R[..., 1:-1] - cell.G[1:-1] + _diff(Jp) / ave_dgrid
    dphi = _diff(phi)
    charge = -n + p + cell.Ndop
    pois = (ave_eps[:-1] * dphi[..., :-1] / dg[:-1] - ave_eps[1:] * dphi[..., 1:] / dg[1:]) / ave_dgrid \
        - charge[..., 1:-1]
    return ddn, ddp, pois


def residual_F(cell: Cell, phi, phi_n, phi_p, v):
    """deltapv's F(u) split by block: {'ddn', 'ddp', 'pois': [..., N-2], 'contacts': [..., 6]}."""
    ddn, ddp, pois = interior_residuals(cell, phi, phi_n, phi_p)
    return {"ddn": ddn, "ddp": ddp, "pois": pois, "contacts": contact_residuals(cell, phi, phi_n, phi_p, v)}


def scaled_residual_F(cell: Cell, phi, phi_n, phi_p, v, J_scale):
    """The same blocks made dimensionless for a loss: continuity / max|G|, Poisson / max(n, p, |Ndop|),
    current-type contact rows / J_scale (pass max(|Jn| + |Jp|) of the reference, shape [...])."""
    F = residual_F(cell, phi, phi_n, phi_p, v)
    n, p = n_density(cell, phi, phi_n), p_density(cell, phi, phi_p)
    Gs = float(np.max(np.abs(np.asarray(cell.G.detach().cpu() if _is_t(cell.G) else cell.G))))
    nd = _abs(cell.Ndop)
    qs = n[..., 1:-1]
    qs = qs + (p[..., 1:-1] - qs) * (p[..., 1:-1] > qs)
    qs = qs + (nd[1:-1] - qs) * (nd[1:-1] > qs)
    c = F["contacts"]
    Js = J_scale[..., None]
    c_scaled = [c[..., 0] / Js[..., 0], c[..., 1] / Js[..., 0], c[..., 2],
                c[..., 3] / Js[..., 0], c[..., 4] / Js[..., 0], c[..., 5]]
    return {"ddn": F["ddn"] / Gs, "ddp": F["ddp"] / Gs, "pois": F["pois"] / qs,
            "contacts": torch.stack(c_scaled, -1) if _is_t(phi) else np.stack(c_scaled, -1)}


# ------------------------------------------------------------------ convergence mask (numpy, data only)
def convergence_mask(cell: Cell, phi, phi_n, phi_p, v, Jn_stored, Jp_stored):
    """Which stored dPV cells and voltages are converged solutions of F (numpy, shapes [nV, N]).

    Returns (node_ok [nV, N] bool, voltage_ok [nV] bool, diag dict). A node is kept when its continuity rows
    are <= CONTINUITY_TOL and its Poisson row <= POISSON_TOL (contacts are judged per voltage); a voltage is
    kept when the total-current spread <= SPREAD_TOL and every contact row <= ROBIN_TOL (potential rows
    must be exact: <= 1e-9). Unconverged cells must be excluded from data, physics and metric terms."""
    Jscale = np.maximum(np.max(np.abs(Jn_stored) + np.abs(Jp_stored), axis=-1), 1e-300)
    S = scaled_residual_F(cell, phi, phi_n, phi_p, v, Jscale)
    nV, N = phi.shape
    node_ok = np.ones((nV, N), dtype=bool)
    interior = (np.abs(S["ddn"]) <= CONTINUITY_TOL) & (np.abs(S["ddp"]) <= CONTINUITY_TOL) \
        & (np.abs(S["pois"]) <= POISSON_TOL)
    node_ok[:, 1:-1] = interior
    Jt = Jn_stored + Jp_stored
    spread = (Jt.max(-1) - Jt.min(-1)) / Jscale
    c = np.abs(S["contacts"])
    voltage_ok = (spread <= SPREAD_TOL) & np.all(c[:, [0, 1, 3, 4]] <= ROBIN_TOL, axis=-1) \
        & np.all(c[:, [2, 5]] <= 1e-9, axis=-1)
    node_ok &= voltage_ok[:, None]
    return node_ok, voltage_ok, {"spread": spread, "contacts": c,
                                 "ddn": np.abs(S["ddn"]), "ddp": np.abs(S["ddp"]), "pois": np.abs(S["pois"])}
