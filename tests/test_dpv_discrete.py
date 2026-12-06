"""dpv_discrete is deltapv's F(u): backend-neutral, continuous across the Taylor switch, and zero on dPV data.

The data tests need the 500-node base B (env DPV_BASE_B, workstation ~/smindiola/data/base_b); they are
skipped elsewhere. Run on the workstation (no local runs).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from Staged_PINN_Solar import dpv_device, dpv_discrete as dd
from Staged_PINN_Solar.scaling import Scales

BASE_B = Path(os.environ.get("DPV_BASE_B", str(Path.home() / "smindiola/data/base_b")))
needs_data = pytest.mark.skipif(not (BASE_B / dpv_device.SPLIT_FILE).is_file(), reason="base B not available")


def _synthetic_cell(N=40, seed=0):
    rng = np.random.default_rng(seed)
    one = np.ones(N)
    return dd.Cell(grid=np.cumsum(rng.uniform(0.5, 1.5, N)), Chi=4.0 / 0.02585 * one, Eg=1.3 / 0.02585 * one,
                   Nc=0.05 * one, Nv=1.0 * one, mn=100 * one, mp=50 * one, eps=11.0 * one,
                   Ndop=np.where(np.arange(N) < N // 2, 0.01, -0.05), tn=1e3 * one, tp=1e3 * one,
                   Et=0 * one, Br=1e-3 * one, Cn=1e-6 * one, Cp=1e-6 * one, G=rng.uniform(0, 1e-3, N),
                   Snl=1e3, Snr=0.0, Spl=0.0, Spr=1e3)


def _synthetic_pots(N=40, seed=1):
    rng = np.random.default_rng(seed)
    phi = -160 + rng.normal(0, 3, (3, N)).cumsum(-1) * 0.1
    return phi, rng.normal(0, 1, (3, N)), rng.normal(-50, 1, (3, N))


def test_numpy_and_torch_give_the_same_F():
    cell = _synthetic_cell()
    phi, pn, pp = _synthetic_pots()
    v = np.array([0.0, 10.0, 20.0])
    Fn = dd.residual_F(cell, phi, pn, pp, v)
    t = lambda a: torch.as_tensor(a, dtype=torch.float64)
    Ft = dd.residual_F(cell.to(t(phi)), t(phi), t(pn), t(pp), t(v))
    for k in Fn:
        assert np.allclose(Fn[k], Ft[k].numpy(), rtol=1e-12, atol=0), k


def test_bernoulli_factor_is_continuous_across_the_taylor_switch():
    psi0 = np.array([3.0, 3.0])
    for sign in (+1, -1):
        below = dd._bernoulli_q(psi0, psi0 - np.array([0.999e-5, -0.999e-5]), sign)
        above = dd._bernoulli_q(psi0, psi0 - np.array([1.001e-5, -1.001e-5]), sign)
        assert np.allclose(below, above, rtol=1e-8)


def test_torch_gradient_is_finite_through_the_sg_currents():
    cell = _synthetic_cell()
    phi, pn, pp = (torch.as_tensor(a, dtype=torch.float64).requires_grad_(True) for a in _synthetic_pots())
    c = cell.to(phi)
    (dd.Jn_faces(c, phi, pn).sum() + dd.Jp_faces(c, phi, pp).sum()).backward()
    assert all(torch.isfinite(x.grad).all() for x in (phi, pn, pp))


def _devices(k_per_material=3):
    rows = dpv_device.read_split(BASE_B)
    specs = dpv_device.xi_specs([r for r in rows if r["split"] == "train"])
    sp = dpv_device.split_refs(BASE_B, rows)
    seen, out = {}, []
    for ref in sp["train"] + sp["val"] + sp["test"]:
        if seen.get(ref.material, 0) < k_per_material and ref.source.is_file():
            seen[ref.material] = seen.get(ref.material, 0) + 1
            out.append((ref, dpv_device.load_device(ref, specs)))
    return out


@needs_data
def test_sg_faces_reproduce_the_stored_dpv_currents():
    for ref, dev in _devices():
        cell = dd.cell_from_device(dev, ref.material)
        Jn = dd.Jn_faces(cell, dev.phi, dev.phi_n)
        Jp = dd.Jp_faces(cell, dev.phi, dev.phi_p)
        scale = np.max(np.abs(dev.J_n) + np.abs(dev.J_p), axis=1, keepdims=True)
        assert np.max(np.abs(Jn - dev.J_n) / scale) < 1e-6, ref.uid
        assert np.max(np.abs(Jp - dev.J_p) / scale) < 1e-6, ref.uid


@needs_data
def test_voltage_is_added_at_x_equal_L_and_terminal_current_matches():
    s = Scales()
    for ref, dev in _devices():
        cell = dd.cell_from_device(dev, ref.material)
        v = dev.V / s.V_th
        c = dd.contact_residuals(cell, dev.phi, dev.phi_n, dev.phi_p, v)
        assert np.max(np.abs(c[:, [2, 5]])) < 1e-9, ref.uid
        if np.max(np.abs(v)) > 1:
            wrong = dd.contact_residuals(cell, dev.phi, dev.phi_n, dev.phi_p, -v)
            assert np.max(np.abs(wrong[:, 5])) > 1, ref.uid
        J = s.J0 * dd.terminal_current(cell, dev.phi, dev.phi_n, dev.phi_p)
        assert np.allclose(J, dev.J, rtol=1e-6, atol=1e-9), ref.uid


@needs_data
def test_convergence_mask_keeps_almost_every_stored_cell():
    s = Scales()
    kept = []
    for ref, dev in _devices():
        cell = dd.cell_from_device(dev, ref.material)
        node_ok, voltage_ok, _ = dd.convergence_mask(cell, dev.phi, dev.phi_n, dev.phi_p, dev.V / s.V_th,
                                                     dev.J_n, dev.J_p)
        assert node_ok.shape == dev.phi.shape and voltage_ok.shape == dev.V.shape
        kept.append(node_ok.mean())
    assert np.mean(kept) > 0.95
