"""Invariants of the r19 continuous physics loss (Section 11, Eqs. 48-49) and its dPV floor.

The synthetic tests run anywhere; the floor test needs the 500-node base B (env DPV_BASE_B, workstation
~/smindiola/data/base_b) and reads train devices only. Run on the workstation (no local runs).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from Staged_PINN_Solar import dpv_device, dpv_discrete as dd
from Staged_PINN_Solar import physics_r19 as P19
from Staged_PINN_Solar.scaling import Scales

BASE_B = Path(os.environ.get("DPV_BASE_B", str(Path.home() / "smindiola/data/base_b")))
needs_data = pytest.mark.skipif(not (BASE_B / dpv_device.SPLIT_FILE).is_file(), reason="base B not available")


def _t(a):
    return torch.as_tensor(a, dtype=torch.float64)


def _faces(seed=0, size=(4, 30)):
    g = torch.Generator().manual_seed(seed)
    J = torch.randn(size, generator=g, dtype=torch.float64)
    mu = torch.rand(size[0], 1, generator=g, dtype=torch.float64) * 100 + 1
    dens = torch.rand(size, generator=g, dtype=torch.float64) * 1e-3 + 1e-6
    dphi = torch.randn(size, generator=g, dtype=torch.float64)
    jgen = torch.rand(size[0], 1, generator=g, dtype=torch.float64) + 0.5
    return J, mu, dens, dphi, jgen


def test_transport_residual_is_eq6_in_generation_scale():
    J, mu, dens, dphi, jgen = _faces()
    r = P19.transport(J, mu, dens, dphi, jgen)
    expected = (J / jgen - mu * dens * dphi / jgen) / 1e-2
    assert torch.allclose(r, expected, rtol=1e-12, atol=0)
    # A state satisfying Eq. 6 exactly has zero residual.
    assert torch.equal(P19.transport(mu * dens * dphi, mu, dens, dphi, jgen), torch.zeros_like(J))


def test_transport_residual_has_no_density_divisor():
    J, mu, dens, dphi, jgen = _faces(seed=1)
    err = torch.full_like(J, 0.3)  # the same current error, in units of J_gen, at every face
    residuals = []
    for scale in (1e-3, 1.0, 1e3):
        c = dens * scale
        residuals.append(P19.transport(mu * c * dphi + err * jgen, mu, c, dphi, jgen))
    for r in residuals:
        assert torch.allclose(r, err / P19.TAU_K, rtol=1e-9, atol=0)
    # Control: r18's form (face width times the error over the detached mu c) does depend on the density scale.
    r18 = [(err * jgen) * 0.1 / (mu * dens * s) for s in (1e-3, 1.0, 1e3)]
    assert not torch.allclose(r18[0], r18[2])


def test_transport_gradient_flows_through_density():
    J, mu, _, dphi, jgen = _faces(seed=2)
    phi = torch.randn_like(J).requires_grad_(True)
    n = torch.exp(phi - 5.0)
    P19.transport(J, mu, n, dphi, jgen).sum().backward()
    analytic = -mu * n.detach() * dphi / jgen / P19.TAU_K
    assert torch.allclose(phi.grad, analytic, rtol=1e-10, atol=0)
    assert phi.grad.abs().min() > 0


def test_poisson_residual_divides_by_detached_qstar():
    g = torch.Generator().manual_seed(3)
    n = (torch.rand(3, 20, generator=g, dtype=torch.float64) * 2).requires_grad_(True)
    p = torch.rand(3, 20, generator=g, dtype=torch.float64) * 2
    nd = torch.randn(3, 20, generator=g, dtype=torch.float64)
    eps = torch.full((3, 1), 11.0, dtype=torch.float64)
    phi_xx = torch.randn(3, 20, generator=g, dtype=torch.float64)
    r = P19.poisson(eps, phi_xx, n, p, nd)
    qstar = torch.maximum(torch.maximum(n.detach(), p), nd.abs())
    assert torch.allclose(r, (-eps * phi_xx - (p - n.detach() + nd)) / qstar / 1e-2, rtol=1e-12, atol=0)
    r.sum().backward()
    # d r / d n = 1 / (q* tau_P): the divisor contributes nothing to the gradient.
    assert torch.allclose(n.grad, 1.0 / qstar / P19.TAU_P, rtol=1e-12, atol=0)


def test_continuity_residual_signs_and_scale():
    jx, G, R = _t([[0.2, -0.1]]), _t([[1.0, 0.5]]), _t([[0.3, 0.4]])
    gmax = _t([[2.0]])
    rn = P19.continuity(jx, G, R, gmax, "n")
    rp = P19.continuity(-jx, G, R, gmax, "p")
    assert torch.allclose(rn, (jx + G - R) / 2.0 / 1e-2)
    # With J_p' = -J_n' (constant terminal current) the hole residual is the electron one with the sign changed.
    assert torch.allclose(rp, -rn)
    with pytest.raises(ValueError):
        P19.continuity(jx, G, R, gmax, "x")


def test_admitted_points_exclude_contact_and_junction():
    idx = torch.arange(20)[None, :]
    ju = torch.tensor([10])
    nodes = P19.node_mask(idx, ju)[0].tolist()
    faces = P19.face_mask(idx, ju)[0].tolist()
    assert [i for i, ok in enumerate(nodes) if not ok] == [0, 9, 10, 11, 12]
    assert [i for i, ok in enumerate(faces) if not ok] == [8, 9, 10, 11, 12]


def test_masked_mean_square_ignores_excluded_points():
    r = _t([[1.0, 2.0, 1e30]])
    mask = torch.tensor([[True, True, False]])
    assert P19.masked_mean_square(r, mask).item() == pytest.approx(2.5)
    assert P19.masked_mean_square(r, torch.ones_like(mask)).item() > 1e50


def test_loss_weights_are_ten_and_one():
    data = {"phi": _t(1.0), "phi_n": _t(2.0), "phi_p": _t(0.0), "Jn": _t(0.0), "Jp": _t(0.5)}
    phys = {"poisson": _t(1.0), "continuidad_n": _t(2.0), "continuidad_p": _t(100.0),
            "transporte_n": _t(3.0), "transporte_p": _t(4.0)}
    assert P19.total_loss(data, phys).item() == pytest.approx(10 * 3.5 + 10.0)
    assert P19.total_loss(data, phys, physics_weight=0.0).item() == pytest.approx(35.0)


def _train_devices(k_per_material=3):
    rows = dpv_device.read_split(BASE_B)
    specs = dpv_device.xi_specs([r for r in rows if r["split"] == "train"])
    sp = dpv_device.split_refs(BASE_B, rows)
    seen, out = {}, []
    for ref in sp["train"]:
        if seen.get(ref.material, 0) < k_per_material and ref.source.is_file():
            seen[ref.material] = seen.get(ref.material, 0) + 1
            out.append((ref, dpv_device.load_device(ref, specs)))
    return out


@needs_data
def test_dpv_floor_of_transport_is_below_tau_k():
    """On converged dPV states (finite-difference transport, face density the geometric mean of its nodes, junction
    faces and faces touching an unconverged node excluded, guide rules 6 and 9) |r_K| < 1, i.e. the reference's own
    current error is below tau_K = 1 % of J_gen, at 99 % of faces."""
    scaled, vth = [], Scales().V_th
    for ref, dev in _train_devices():
        cell = dd.cell_from_device(dev, ref.material)
        n = dd.n_density(cell, dev.phi, dev.phi_n)
        p = dd.p_density(cell, dev.phi, dev.phi_p)
        h = np.diff(cell.grid)
        jgen = float(np.mean(cell.G) * (cell.grid[-1] - cell.grid[0]))
        ju = int(np.flatnonzero(np.sign(cell.Ndop) != np.sign(cell.Ndop[0]))[0])
        faces = np.arange(len(h))
        node_ok, _, _ = dd.convergence_mask(cell, dev.phi, dev.phi_n, dev.phi_p, dev.V / vth, dev.J_n, dev.J_p)
        ok = ((faces < ju - 2) | (faces > ju + 2))[None, :] & node_ok[:, :-1] & node_ok[:, 1:]
        for J, mu, c, q in ((dev.J_n, cell.mn, n, dev.phi_n), (dev.J_p, cell.mp, p, dev.phi_p)):
            c_face = np.sqrt(c[..., :-1] * c[..., 1:])
            mu_face = mu[:-1]
            r = P19.transport(_t(J), _t(mu_face), _t(c_face), _t(np.diff(q, axis=-1) / h), jgen)
            scaled.append(r.numpy()[ok])
    a = np.abs(np.concatenate(scaled))
    assert a.size > 0 and np.isfinite(a).all()
    q99 = float(np.quantile(a, 0.99))
    print(f"dPV transport floor: p99 {q99:.3e}, max {a.max():.3e} over {a.size} faces")
    assert q99 < 1.0, q99
