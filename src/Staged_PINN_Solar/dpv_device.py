"""One dPV base-B device: reader, coordinate, network inputs and dimensionless constants (proposal r19, Sections 2-3).

Base B stores one flat group per device named `<origin>__<key>` (datasets V, J, Jn, Jp, G, phi_eq, x_cm, pots;
scalar attributes for the material and the design), either one file per material, `dpvB_<material>.h5`, with the
split in `split_m.csv` (the workstation's ~/smindiola/data/base_b), or, in the frozen split's files
(`dpv_set.fixed_root`), one top-level group per material holding the groups unchanged. Group names repeat across
materials, so a device is identified by `<material>/<group>`.

Two conventions differ between origins and are unified here (measured, `tests/test_dpv_device.py`):

* `x_cm` is the Debye coordinate x / L_D (C0 = 1e19 cm^-3) for origins E1A / E1B and centimetres for dpvB2 /
  dpvB1_cancelled. Both give x_hat = x / x[-1]; the loader's Debye coordinate is x_hat (L_n + L_p) / L_D, so
  `Device.delta` = L_D / (L_n + L_p) for every origin (Eq. 2 with the global C0);
* nothing else differs: G, the potentials and the stored interface currents are deltapv's dimensionless fields
  for the global scales C0 = 1e19, mu0 = 1 in every origin.

Base B stores no trap level and no P_in: Et = 0 and P_in = 899.9167906 W/m^2. The network inputs are the 11
parameters of Eq. 25 (`XI_PARAMS`), min-max over the TRAINING devices (Eq. 3, first line). The material
constants of Eqs. 4 and 8 and the contact velocities of Eq. 9 are made dimensionless here, once, for
`dpv_discrete.cell_from_device`; the densities, recombination and currents themselves live only in `dpv_discrete`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .scaling import Scales

__provenance__ = {
    "revision": "research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r19.md",
    "sections": ["2", "3"],
    "equations": ["2", "3", "4", "8", "9", "25"],
    "invariants": [
        "split_holds_2024_devices_unique_by_material_and_group",
        "device_unifies_the_coordinate_of_every_origin",
        "device_material_equals_its_attributes",
        "inputs_are_eleven_normalized_parameters",
        "contact_velocities_are_the_selective_e1_contacts",
    ],
}

SPLIT_FILE = "split_m.csv"
MATERIALS = ("E1gen", "InP", "CdTe", "Si")
DEBYE_ORIGINS = ("E1A", "E1B")                       # x_cm stored as x / L_D; every other origin in cm
P_IN_STD = 899.9167906040965                         # W/m^2, dPV's standard spectrum

#: Eq. 25: the 11 parameters of the network input, with g_j = log10 or identity. chi, Br, A are not inputs.
XI_PARAMS = (("Nd_n", "log"), ("Na_p", "log"), ("L_n", "lin"), ("L_p", "lin"), ("Eg", "lin"), ("Nc", "log"),
             ("Nv", "log"), ("eps", "lin"), ("mn", "log"), ("mp", "log"), ("tau", "log"))

#: material key -> group attribute (Et is not stored: 0).
_MATERIAL_ATTRS = dict(Chi="Chi", Eg="Eg", eps="eps", Nc="Nc", Nv="Nv", mn="mn", mp="mp", tn="tn", tp="tp", Br="Br")
#: The E1 contacts of every base-B device (cm/s): selective, Snr = Spl = 0 (guide docs/dpv-canonical.md, Section 1).
CONTACT_VELOCITIES_CM_S = dict(Snl=1e7, Snr=0.0, Spl=0.0, Spr=1e7)
_CONSISTENCY_RTOL = 1e-6


@dataclass(frozen=True)
class DeviceRefM:
    """A pointer to one base-B device (`<origin>__<key>` in `source`); nothing is read until `load_device`."""

    group: str
    material: str
    origin: str
    source: Path
    n_V: int = 0

    @property
    def uid(self) -> str:
        """Unique over base B (group names repeat across materials)."""
        return f"{self.material}/{self.group}"

    @property
    def key(self) -> str:
        """The device's path inside `source`: `<group>` in dpvB_<material>.h5."""
        return self.group


@dataclass
class Device:
    ref: DeviceRefM
    xi: dict                 # the 11 design and material parameters of Eq. 25, physical units
    u: np.ndarray            # xi normalized to [0, 1] over the training devices (Eq. 3); empty without specs
    V: np.ndarray            # applied voltages [V]
    x_debye: np.ndarray      # nodes in units of L_D
    G: np.ndarray            # dimensionless generation
    phi_eq: np.ndarray
    phi: np.ndarray          # (n_V, N)
    phi_n: np.ndarray
    phi_p: np.ndarray
    J_n: np.ndarray          # (n_V, N-1) Scharfetter-Gummel interface currents (dimensionless)
    J_p: np.ndarray
    pce: float               # dPV efficiency (fraction)
    xi_specs: tuple          # per input: (name, 'log'|'lin', min, max)
    J: np.ndarray            # dPV terminal current per voltage [A/cm^2]
    p_in_std: float          # standard-spectrum power [W/m^2]
    material: dict           # the device's constants (keys of _MATERIAL_ATTRS plus Et)

    def delta(self, scales: Scales) -> float:
        """Eq. 2: delta = L_D / L_total = 1 / x_D(L_total)."""
        return 1.0 / float(self.x_debye[-1])

    @property
    def x_hat(self) -> np.ndarray:
        return self.x_debye / self.x_debye[-1]


@dataclass(frozen=True)
class Material:
    """Dimensionless per-node constants of Eqs. 4 and 8 (densities over C0, energies over V_th, times over t0):
    effective densities, affinity, gap, permittivity, mobilities, SRH lifetimes, trap level, radiative
    coefficient and net doping (donors positive). Auger is per material, in `dpv_discrete.AUGER_COEFF_CM6_S`."""

    Nc: np.ndarray
    Nv: np.ndarray
    chi: np.ndarray
    Eg: np.ndarray
    eps_r: np.ndarray
    mu_n: np.ndarray
    mu_p: np.ndarray
    tau_n: np.ndarray
    tau_p: np.ndarray
    Et: np.ndarray
    Br: np.ndarray
    Ndop: np.ndarray


@dataclass(frozen=True)
class Contacts:
    """Dimensionless surface velocities S / v0 of Eq. 9."""

    S_n0: float
    S_n1: float
    S_p0: float
    S_p1: float


def source_file(root: Path, material: str) -> Path:
    return Path(root) / f"dpvB_{material}.h5"


def read_split(root) -> list[dict]:
    """Every row of base B's split_m.csv (columns group, material, origin, split, n_voltajes and the parameters)."""
    with open(Path(root) / SPLIT_FILE, newline="") as f:
        return list(csv.DictReader(f))


def split_refs(root, rows: list | None = None) -> dict:
    """{'train', 'val', 'test'}: the references of base B's split, in the file's order."""
    rows = rows if rows is not None else read_split(root)
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        out[r["split"]].append(DeviceRefM(r["group"], r["material"], r["origin"], source_file(root, r["material"]),
                                          int(r["n_voltajes"])))
    return out


def normalize_xi(xi: dict, specs) -> np.ndarray:
    """Eq. 3 (first line) with Eq. 25: xi_hat_j = (g_j(xi_j) - g_j^min) / (g_j^max - g_j^min), g_j = log10 or
    identity, train min / max."""
    out = []
    for name, kind, lo, hi in specs:
        g = (lambda v: np.log10(v)) if kind == "log" else (lambda v: v)
        out.append((g(xi[name]) - g(lo)) / (g(hi) - g(lo)))
    return np.asarray(out)


def xi_specs(rows: list[dict]) -> tuple:
    """Eq. 25: (name, 'log'|'lin', min, max) of each input over the given rows (pass the TRAINING rows)."""
    specs = []
    for name, kind in XI_PARAMS:
        v = np.array([float(r[name]) for r in rows])
        specs.append((name, kind, float(v.min()), float(v.max())))
    return tuple(specs)


def material_of(attrs) -> dict:
    """The device's constants from its group attributes (tn = tp = tau, Et = 0)."""
    m = {k: float(attrs[a]) for k, a in _MATERIAL_ATTRS.items()}
    m["Et"] = 0.0
    return m


def load_device(ref: DeviceRefM, specs: tuple = ()) -> Device:
    """One base-B device on the loader's unified coordinate (module docstring)."""
    scales = Scales()
    with h5py.File(ref.source, "r") as f:
        g = f[ref.key]
        a = g.attrs
        n_v = int(a["n_voltajes"])
        x = g["x_cm"][()]
        L = float(a["L_n"]) + float(a["L_p"])
        x_end_cm = float(x[-1]) * scales.L_D if ref.origin in DEBYE_ORIGINS else float(x[-1])
        if abs(x_end_cm - L) > _CONSISTENCY_RTOL * L:
            raise ValueError(f"{ref.uid}: x[-1] reads {x_end_cm:.6e} cm, L_n + L_p = {L:.6e} cm")
        x_hat = x / x[-1]
        xi = {name: float(a[name]) for name, _ in XI_PARAMS}
        pots = g["pots"][:n_v]
        return Device(
            ref=ref, xi=xi, u=normalize_xi(xi, specs) if specs else np.zeros(0), V=g["V"][:n_v],
            x_debye=x_hat * (L / scales.L_D), G=g["G"][()], phi_eq=g["phi_eq"][()],
            phi=pots[:, 0], phi_n=pots[:, 1], phi_p=pots[:, 2], J_n=g["Jn"][:n_v], J_p=g["Jp"][:n_v],
            pce=float(a["eff"]), xi_specs=tuple(specs), J=g["J"][:n_v], p_in_std=P_IN_STD,
            material=material_of(a))


def device_material(dev: Device, scales: Scales) -> Material:
    """The device's constants, dimensionless, with its doping step (layer 1 holds x <= L_n)."""
    m, n = dev.material, len(dev.x_debye)
    x_cm = dev.x_debye * scales.L_D
    donor = x_cm <= dev.xi["L_n"] * (1.0 + 1e-9)
    Ndop = np.where(donor, dev.xi["Nd_n"], -dev.xi["Na_p"]) / scales.C0
    full = lambda v: np.full(n, float(v))
    return Material(
        Nc=full(m["Nc"] / scales.C0), Nv=full(m["Nv"] / scales.C0),
        chi=full(m["Chi"] / scales.V_th), Eg=full(m["Eg"] / scales.V_th), eps_r=full(m["eps"]),
        mu_n=full(m["mn"] / scales.mu0), mu_p=full(m["mp"] / scales.mu0),
        tau_n=full(m["tn"] / scales.t0), tau_p=full(m["tp"] / scales.t0),
        Et=full(m["Et"] / scales.V_th), Br=full(m["Br"] * scales.C0 * scales.t0), Ndop=Ndop)


def device_contacts(scales: Scales) -> Contacts:
    c = CONTACT_VELOCITIES_CM_S
    return Contacts(c["Snl"] / scales.v0, c["Snr"] / scales.v0, c["Spl"] / scales.v0, c["Spr"] / scales.v0)
