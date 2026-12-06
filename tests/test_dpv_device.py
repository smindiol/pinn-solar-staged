"""Invariants of dpv_device.py (base B: proposal r19 Sections 2-3, Eqs. 2, 3, 4, 8, 9, 25).

The data tests need the 500-node base B (env DPV_BASE_B, workstation ~/smindiola/data/base_b); they are skipped
elsewhere. Run on the workstation (no local runs).
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from Staged_PINN_Solar import dpv_device, pce
from Staged_PINN_Solar.scaling import Scales

BASE_B = Path(os.environ.get("DPV_BASE_B", str(Path.home() / "smindiola/data/base_b")))
needs_base_b = pytest.mark.skipif(not (BASE_B / dpv_device.SPLIT_FILE).is_file(), reason="base B not available")
S = Scales()

#: one device per origin (and the materials beyond E1gen)
ORIGINS = [("E1A", "E1gen"), ("E1B", "E1gen"), ("dpvB2", "E1gen"), ("dpvB2", "Si"), ("dpvB1_cancelled", "InP")]


@pytest.fixture(scope="module")
def rows():
    return dpv_device.read_split(BASE_B)


@pytest.fixture(scope="module")
def refs(rows):
    s = dpv_device.split_refs(BASE_B, rows)
    return {r.uid: r for r in s["train"] + s["val"] + s["test"]}


def _first(rows, origin, material):
    r = next(r for r in rows if r["origin"] == origin and r["material"] == material)
    return f"{r['material']}/{r['group']}", r


@needs_base_b
def test_split_holds_2024_devices_unique_by_material_and_group(rows, refs) -> None:
    """Base B's split_m.csv holds 2024 devices, unique by <material>/<group> (group names repeat across materials),
    every material in train."""
    assert len(rows) == 2024 and len(refs) == 2024
    assert len({r["group"] for r in rows}) < 2024
    assert {r["material"] for r in rows if r["split"] == "train"} == set(dpv_device.MATERIALS)


@needs_base_b
@pytest.mark.parametrize("origin,material", ORIGINS)
def test_device_unifies_the_coordinate_of_every_origin(rows, refs, origin, material) -> None:
    """Eq. 2: x_hat = x / x[-1] in [0, 1]; delta = L_D / (L_n + L_p) whether x_cm was stored in Debye units (E1A,
    E1B) or in cm (dpvB2, dpvB1_cancelled); the stored currents' face mean reproduces the stored efficiency with
    P_in = 899.9167906 W/m^2."""
    uid, row = _first(rows, origin, material)
    dev = dpv_device.load_device(refs[uid])
    L = float(row["L_n"]) + float(row["L_p"])
    assert dev.x_hat[0] == 0.0 and dev.x_hat[-1] == 1.0 and np.all(np.diff(dev.x_hat) > 0)
    assert dev.delta(S) == pytest.approx(S.L_D / L, rel=1e-12)
    with h5py.File(refs[uid].source, "r") as f:
        x = f[refs[uid].key]["x_cm"][()]
    stored_cm = x * S.L_D if origin in dpv_device.DEBYE_ORIGINS else x
    assert np.allclose(dev.x_debye * S.L_D, stored_cm, rtol=1e-9, atol=0.0)
    J = S.J0 * np.mean(dev.J_n + dev.J_p, axis=-1)
    s = pce.jv_summary(np.asarray(dev.V), J, dev.p_in_std)
    assert dev.p_in_std == dpv_device.P_IN_STD
    assert s["pce"] == pytest.approx(dev.pce, rel=1e-6)


@needs_base_b
@pytest.mark.parametrize("origin,material", ORIGINS)
def test_device_material_equals_its_attributes(rows, refs, origin, material) -> None:
    """The constants of Eqs. 4 and 8 are the device's own attributes (Et = 0), made dimensionless with the global
    C0 = 1e19, mu0 = 1; the doping step sits at L_n."""
    uid, _ = _first(rows, origin, material)
    dev = dpv_device.load_device(refs[uid])
    with h5py.File(refs[uid].source, "r") as f:
        a = dict(f[refs[uid].key].attrs)
    assert dev.material == {"Chi": a["Chi"], "Eg": a["Eg"], "eps": a["eps"], "Nc": a["Nc"], "Nv": a["Nv"],
                            "mn": a["mn"], "mp": a["mp"], "tn": a["tn"], "tp": a["tp"], "Br": a["Br"], "Et": 0.0}
    assert a["tn"] == a["tp"] == a["tau"]
    m = dpv_device.device_material(dev, S)
    assert m.Nc[0] == pytest.approx(a["Nc"] / S.C0) and m.Nv[0] == pytest.approx(a["Nv"] / S.C0)
    assert m.Eg[0] == pytest.approx(a["Eg"] / S.V_th) and m.chi[0] == pytest.approx(a["Chi"] / S.V_th)
    assert m.eps_r[0] == a["eps"] and m.mu_n[0] == a["mn"] and m.mu_p[0] == a["mp"]
    assert m.tau_n[0] == pytest.approx(a["tau"] / S.t0) and m.Et[0] == 0.0
    assert m.Br[0] == pytest.approx(a["Br"] * S.C0 * S.t0)
    x_cm = dev.x_debye * S.L_D
    assert np.all(m.Ndop[x_cm <= a["L_n"] * (1 - 1e-6)] == pytest.approx(a["Nd_n"] / S.C0))
    assert np.all(m.Ndop[x_cm > a["L_n"] * (1 + 1e-6)] == pytest.approx(-a["Na_p"] / S.C0))


@needs_base_b
def test_inputs_are_eleven_normalized_parameters(rows, refs) -> None:
    """Eqs. 3 and 25: 11 inputs in order, log10 for Nd, Na, Nc, Nv, mn, mp, tau; min-max over the TRAINING rows;
    train devices land in [0, 1] and the extremes are reached; chi, Br, A are not inputs."""
    train = [r for r in rows if r["split"] == "train"]
    specs = dpv_device.xi_specs(train)
    assert [s[0] for s in specs] == ["Nd_n", "Na_p", "L_n", "L_p", "Eg", "Nc", "Nv", "eps", "mn", "mp", "tau"]
    assert {s[0] for s in specs if s[1] == "log"} == {"Nd_n", "Na_p", "Nc", "Nv", "mn", "mp", "tau"}
    assert not {"Chi", "Br", "A"} & {s[0] for s in specs}
    U = np.stack([dpv_device.normalize_xi({k: float(r[k]) for k, _ in dpv_device.XI_PARAMS}, specs)
                  for r in train])
    assert U.shape == (len(train), 11) and U.min() >= 0.0 and U.max() <= 1.0 + 1e-12
    assert np.allclose(U.min(axis=0), 0.0) and np.allclose(U.max(axis=0), 1.0)
    for origin, material in ORIGINS[:3]:
        uid, _ = _first(train, origin, material)
        dev = dpv_device.load_device(refs[uid], specs)
        assert dev.u.shape == (11,) and np.all((dev.u >= 0) & (dev.u <= 1 + 1e-12))


def test_contact_velocities_are_the_selective_e1_contacts() -> None:
    """Eq. 9 in base B: Snl = Spr = 1e7 cm/s, Snr = Spl = 0, over v0."""
    c = dpv_device.device_contacts(S)
    assert c.S_n0 == pytest.approx(1e7 / S.v0) and c.S_p1 == pytest.approx(1e7 / S.v0)
    assert c.S_n1 == 0.0 and c.S_p0 == 0.0
