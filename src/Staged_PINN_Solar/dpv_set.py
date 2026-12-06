"""The fixed dPV split packed for training and evaluation (proposal r19, Section 1: Eqs. 1-3, 25, 28 and 40).

One split of the frozen base_fixed files (guide rule 10) becomes one `DeviceSet` resident on a device:

* every device's stored state (phi, phi_n, phi_p on the 500 nodes, J_n and J_p on the 499 faces), material constants,
  grid, generation and doping, in deltapv's dimensionless units (Eqs. 1-3; V enters as V / V_th);
* the inputs x: the 11 device parameters min-max normalised over the TRAIN rows (Eq. 25), the material one-hot and
  the junction position s_j last (read only by the network's junction features);
* J_gen = mean(G) (x_L - x_0), the current scale of Eq. 40;
* the maximum-power window: nine stored voltages, six below and two above the stored V_mp (Eq. 28);
* a consistency check of the stored data: the stored currents are the Scharfetter-Gummel currents of the stored
  potentials to 5e-5 of J_gen (guide rule 1).

Only the train and val splits are read: the 196 test devices are never loaded by development code (guide rule 10).
The validation panel (179 devices of the generalisation study) is read with `load_panel`; with val it is the one
validation set of 374 devices.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from . import dpv_device, pce
from . import dpv_discrete as dd
from .scaling import Scales

__provenance__ = {
    "revision": "research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r19.md",
    "sections": ["1"],
    "equations": ["1", "2", "3", "25", "28", "40"],
    "invariants": [
        "split_files_are_the_frozen_split",
        "test_split_is_never_loaded",
        "inputs_are_train_minmax_onehot_and_junction",
        "jgen_is_mean_generation_times_length",
        "window_is_six_below_and_two_above_vmp",
        "stored_currents_are_sg_of_stored_potentials",
    ],
}

N = 500
MATERIALS = ("CdTe", "E1gen", "InP", "Si")
MAT_KEYS = ("Chi", "Eg", "Nc", "Nv", "mn", "mp", "eps", "tn", "tp", "Et", "Br", "Cn", "Cp")
SPLIT_SHA = "b007aa06f8f26e6c45840f336eb9b2d6b81142252bdd5c152cebc4156c5033be"
LOADABLE = ("train", "val")
WINDOW = tuple(range(-6, 3))          # offsets of the window around the stored V_mp
STEP_V = 0.05                         # dPV's voltage step, V
SG_TOLERANCE = 5e-5                   # stored vs reconstructed SG currents, in units of J_gen
PANEL_ROOT = Path("/media/labdatos/DATOS/TDG/generalizacion_vmp22_20261125")
PANEL_SITES = (("local", 91), ("universidad", 88))
F64 = torch.float64


class FixedRef(dpv_device.DeviceRefM):
    """A device of a base_fixed file: its group lives at `<material>/<group>` inside `source`."""

    @property
    def key(self) -> str:
        return self.uid


def fixed_root() -> Path:
    """The frozen base_fixed split (guide rule 10; no environment override)."""
    return Path.home() / "smindiola/data/base_fixed"


def split_refs(root: Path, split: str):
    """References of one split of the frozen files, and (train only) the input rows that define the normalisation."""
    if split not in LOADABLE:
        raise ValueError(f"split {split!r} is not loadable here; development code reads only {LOADABLE}")
    path = Path(root) / f"base_fixed_{split}.h5"
    with h5py.File(path, "r") as file:
        if file.attrs["split_sha256"] != SPLIT_SHA or file.attrs["split"] != split:
            raise ValueError(f"unexpected split file: {path}")
        refs = [FixedRef(uid, material, str(g.attrs["origin"]), path, int(g.attrs["n_voltajes"]))
                for material, group in file.items() for uid, g in group.items()]
        rows = [{name: float(file[ref.uid].attrs[name]) for name, _ in dpv_device.XI_PARAMS}
                for ref in refs] if split == "train" else None
    return refs, rows


def load_devices(refs, specs):
    """(ref, Device, Cell) per reference, inputs normalised with the train `specs`."""
    sc = Scales()
    out = []
    for ref in refs:
        dev = dpv_device.load_device(ref, specs)
        out.append((ref, dev, dd.cell_from_device(dev, ref.material, sc)))
    return out


def pack(devs, device):
    """Stack the devices' stored states and constants into tensors (float64; VM marks the stored voltages)."""
    s = Scales()
    D = len(devs)
    Vmax = max(len(dev.V) for _, dev, _ in devs)
    t = lambda a, dt=F64: torch.as_tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
    P = {k: np.zeros(D) for k in MAT_KEYS}
    S = np.zeros((D, N)); XD = np.zeros((D, N)); G = np.zeros((D, N)); ND = np.zeros((D, N))
    XI = np.zeros((D, len(devs[0][1].u) + len(MATERIALS)))
    V = np.zeros((D, Vmax)); VM = np.zeros((D, Vmax), dtype=bool)
    POT = np.zeros((D, Vmax, N, 3)); JN = np.zeros((D, Vmax, N - 1)); JP = np.zeros((D, Vmax, N - 1))
    JT = np.zeros((D, Vmax)); PHI0 = np.zeros(D); PHIL = np.zeros(D)
    for d, (r, dev, c) in enumerate(devs):
        for k in MAT_KEYS:
            arr = np.asarray(getattr(c, k))
            if not np.allclose(arr, arr[0]):
                raise ValueError(f"{r.uid}: material constant {k} varies along the device")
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
    return out


def junctions(B):
    """s_j per device: midpoint of the single N_D sign change (refuses a device with 0 or 2+ changes)."""
    nd, s = B.ND, B.S
    flip = torch.sign(nd[:, 1:]) != torch.sign(nd[:, :-1])
    n = flip.sum(1)
    if not bool((n == 1).all()):
        raise ValueError(f"expected one N_D sign change per device, got counts {sorted(set(n.tolist()))}")
    i = flip.float().argmax(1)
    r = torch.arange(s.shape[0], device=s.device)
    return (s[r, i] + s[r, i + 1]) / 2


def material(B, d):
    """Material constants of devices d as [M, 1] tensors (dd.Cell-compatible namespace)."""
    return SimpleNamespace(**{k: getattr(B, k)[d][:, None] for k in MAT_KEYS})


class DeviceSet:
    """One split on `device`: packed state, inputs, J_gen, the MPP window and the flat (device, voltage) rows."""

    def __init__(self, devs, device):
        sc = Scales()
        self.B = B = pack(devs, device)
        self.uids = B.uids
        self.p_in = np.array([dev.p_in_std for _, dev, _ in devs])
        self.count = B.VM.sum(1).cpu().numpy()
        self.volts = (B.V * sc.V_th).cpu().numpy()
        self.jgen = B.G.mean(-1) * (B.XD[:, -1] - B.XD[:, 0])
        self.sf = (B.S[:, :-1] + B.S[:, 1:]) / 2
        jt = (sc.J0 * (B.JN + B.JP).mean(-1)).cpu().numpy()
        labels = [pce.jv_summary(v[:n], j[:n], pin) for v, j, n, pin in zip(self.volts, jt, self.count, self.p_in)]
        self.vmp = np.array([label["vmax"] for label in labels])
        if not np.isfinite(self.vmp).all():
            raise ValueError("nonfinite stored maximum-power voltage")
        centres = np.array([np.argmin(np.abs(v[:n] - vm)) for v, n, vm in zip(self.volts, self.count, self.vmp)])
        idx = centres[:, None] + np.asarray(WINDOW)
        if np.any(idx[:, 0] < 1) or np.any(idx[:, -1] >= self.count):
            raise ValueError("incomplete stored V_mp window, or a window includes zero bias")
        grid_error = max(float(np.abs(v[:n] - STEP_V * np.arange(n)).max()) for v, n in zip(self.volts, self.count))
        if grid_error > 1e-9:
            raise ValueError(f"stored voltages are not dPV's {STEP_V} V grid (error {grid_error})")
        self.idx = torch.as_tensor(idx, device=device)
        self.window_volts = self.volts[np.arange(B.D)[:, None], idx]
        self.sj = junctions(B)
        self.x = torch.cat((B.XI.float(), self.sj.float()[:, None]), 1)
        d = torch.arange(B.D, device=device)
        self.d = d[:, None].expand_as(self.idx).flatten()
        self.k = self.idx.flatten()
        self.length = B.XD[:, -1:] - B.XD[:, :1]
        self.sg_relative = sg_consistency(self)

    def material(self, d):
        return material(self.B, d)


@torch.no_grad()
def sg_consistency(data: DeviceSet, d=None, k=None) -> float:
    """max |J_stored - SG(stored potentials)| / J_gen over the window states; refuses above SG_TOLERANCE."""
    B = data.B
    d = data.d if d is None else d
    k = data.k if k is None else k
    m = material(B, d)
    phi, fn, fp = B.POT[d, k].unbind(-1)
    h = B.XD[d].diff()
    dn, dp = fn.diff(), fp.diff()
    offset = m.Chi + phi
    psi_n = offset + torch.log(m.Nc)
    psi_p = offset + m.Eg - torch.log(m.Nv)
    jn = m.mn * dd._bernoulli_q(psi_n[:, :-1], psi_n[:, 1:], 1) * (torch.exp(fn[:, :-1]) * torch.expm1(dn)) / h
    jp = m.mp * dd._bernoulli_q(psi_p[:, :-1], psi_p[:, 1:], -1) * (torch.exp(-fp[:, :-1]) * torch.expm1(-dp)) / h
    err = torch.stack(((jn - B.JN[d, k]).abs().amax(1), (jp - B.JP[d, k]).abs().amax(1)), -1).amax(-1)
    rel = (err / data.jgen[d]).max().item()
    if not np.isfinite(rel) or rel > SG_TOLERANCE:
        raise ValueError(f"stored currents differ from SG of the stored potentials: {rel}")
    return rel


def load_split(root, split, specs, device):
    """DeviceSet of one split (train or val) of the frozen files."""
    refs, _ = split_refs(root, split)
    return DeviceSet(load_devices(refs, specs), device)


def load_panel(specs, exclude, device, root: Path = PANEL_ROOT):
    """The 179 validation-panel devices (sites local and universidad), disjoint from `exclude` (train + val uids)."""
    devs = []
    for site, expected in PANEL_SITES:
        path = Path(root) / site / "base_fixed_generalizacion.h5"
        with h5py.File(path, "r") as f:
            refs = [FixedRef(g, mat, str(f[mat][g].attrs["origin"]), path, int(f[mat][g].attrs["n_voltajes"]))
                    for mat in f for g in f[mat]]
        if len(refs) != expected:
            raise ValueError(f"panel {site}: {len(refs)} devices, expected {expected}")
        devs.extend(load_devices(refs, specs))
    devs.sort(key=lambda item: item[0].uid)
    uids = {r.uid.rsplit("/", 1)[-1] for r, _, _ in devs}
    if len(devs) != 179 or len(uids) != 179 or uids & set(exclude):
        raise ValueError("the panel must hold 179 unique devices disjoint from train and val")
    return DeviceSet(devs, device)
