"""Current-only network and physics-loss primitives for UJ B-vs-A.

Reuses:
- Staged_PINN_Solar.scaling.Scales (scaling.py:41-70) for J0 = q * C0 * L_D / t0.
- H02/features.py (features.py:19-63) for denormalize() and physics_groups().
- R0 cell-continuity sign and scaling conventions (UJ/r0/checks.py:3-4,181-188;
  Staged_PINN_Solar/m6c.py:210-211).

Non-leakage / configuration-only provenance (B4):
- features() reads ONLY cache["xi_hat"] and cache["specs"] (plus optional train stats),
  never stored potentials or currents.
- At inference/evaluation, terminal_A_cm2() uses Jgen = Gbar / delta where Gbar = trapz(G, x_hat)
  and delta = L_D / (L_n + L_p) are computed in UJ/r0/build_cache.py:209-211 solely from
  the device configuration's optical generation profile dev.G and layer thicknesses.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

_HERE = Path(__file__).resolve().parent
_PROJECT = _HERE.parents[3]
_STAGED_SRC = os.environ.get("STAGED_SRC") or str(_PROJECT / "implementations" / "pinn-solar-staged" / "src")
if _STAGED_SRC not in sys.path:
    sys.path.insert(0, _STAGED_SRC)

from Staged_PINN_Solar.scaling import Scales  # noqa: E402

_H02_PATH = _HERE.parents[1] / "H02" / "features.py"
_H02_SPEC = importlib.util.spec_from_file_location("h02_features", _H02_PATH)
_H02_MOD = importlib.util.module_from_spec(_H02_SPEC)
_H02_SPEC.loader.exec_module(_H02_MOD)

_J0 = Scales().J0


def _mlp(in_dim: int, width: int, depth: int, out_dim: int = 1) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(dim, width))
        layers.append(nn.Tanh())
        dim = width
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


class UJNet(nn.Module):
    """Current-only network with hard boundary conditions and exact flatness.

    T(x_dev, v) is produced by a separate 4 x 128 tanh MLP that never receives s,
    guaranteeing T is independent of s by construction.
    u(s, x_dev, v) is produced by a depth x width (default 5 x 256) tanh MLP.
    j_n = (1 - s) * T + s * (1 - s) * u
    j_p = T - j_n
    so j_n(1) = 0, j_p(0) = 0, and j_n(s) + j_p(s) = T for all s.
    """

    def __init__(self, n_in: int, width: int = 256, depth: int = 5) -> None:
        super().__init__()
        self.t_head = _mlp(n_in + 1, width=128, depth=4, out_dim=1)
        self.u_head = _mlp(n_in + 2, width=width, depth=depth, out_dim=1)

    def forward(
        self, s: torch.Tensor, x_dev: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_col = v.unsqueeze(-1)
        s_col = s.unsqueeze(-1)
        T = self.t_head(torch.cat((x_dev, v_col), dim=-1)).squeeze(-1)
        u = self.u_head(torch.cat((s_col, x_dev, v_col), dim=-1)).squeeze(-1)
        j_n = (1.0 - s) * T + s * (1.0 - s) * u
        j_p = T - j_n
        return T, j_n, j_p


def features(cache: dict, stats: dict | None = None) -> tuple[np.ndarray, dict]:
    """Build standardised [D, 24] device features from xi_hat + H02 physics_groups.

    Reads ONLY cache['xi_hat'] and cache['specs'] (configuration-derived, never stored
    fields) so val/test evaluation cannot leak. Standardization stats are fit on train
    only (when stats is None) and reused on val/test.
    """
    xi_hat = np.asarray(cache["xi_hat"], dtype=np.float64)
    specs = cache["specs"]
    if isinstance(specs, bytes):
        specs = specs.decode("utf-8")
    elif isinstance(specs, np.ndarray) and specs.ndim == 0:
        specs = str(specs.item())
    physical = _H02_MOD.denormalize(xi_hat, specs)
    groups = _H02_MOD.physics_groups(physical)
    raw = np.hstack((xi_hat, groups)).astype(np.float64)
    if stats is None:
        mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        std = np.where(std > 0.0, std, 1.0)
        stats = {"mean": mean, "std": std}
    x_dev = (raw - stats["mean"]) / stats["std"]
    return x_dev, stats


def resolved_mask(cache: dict, tol: float = 1e-3) -> np.ndarray:
    """Boolean mask [D, Vmax, F-1] of cells where stored data cell floor <= tol for n AND p.

    Uses the R0 cell-balance form (UJ/r0/checks.py:181-188):
      cell_n = |diff(Jn_face / Jgen) / ds - RG_interior / Gbar|
      cell_p = |diff(Jp_face / Jgen) / ds + RG_interior / Gbar|
    """
    x = np.asarray(cache["x"], dtype=np.float64)
    faces = 0.5 * (x[:, :-1] + x[:, 1:])
    ds = np.diff(faces, axis=-1)[:, None, :]
    jgen = np.asarray(cache["Jgen"], dtype=np.float64)[:, None, None]
    gbar = np.asarray(cache["Gbar"], dtype=np.float64)[:, None, None]
    jn = np.asarray(cache["Jn_face"], dtype=np.float64) / jgen
    jp = np.asarray(cache["Jp_face"], dtype=np.float64) / jgen
    target = np.asarray(cache["RG"], dtype=np.float64)[:, :, 1:-1] / gbar
    res_n = np.abs(np.diff(jn, axis=-1) / ds - target)
    res_p = np.abs(np.diff(jp, axis=-1) / ds + target)
    return np.isfinite(res_n) & np.isfinite(res_p) & (res_n <= tol) & (res_p <= tol)


def data_loss(
    T: torch.Tensor, jn: torch.Tensor, jp: torch.Tensor, batch: dict
) -> torch.Tensor:
    """Dimensionless Jgen-scaled MSE against stored face currents and terminal current."""
    jgen = batch["Jgen"]
    jgen_face = jgen.reshape(-1, *([1] * (jn.ndim - 1)))
    j0 = batch.get("J0", _J0)
    target_jn = batch["Jn_face"] / jgen_face
    target_jp = batch["Jp_face"] / jgen_face
    target_T = batch["J_term"] / (j0 * jgen)
    return (
        torch.mean((jn - target_jn) ** 2)
        + torch.mean((jp - target_jp) ** 2)
        + torch.mean((T - target_T) ** 2)
    )


def data_terms(
    T: torch.Tensor, jn: torch.Tensor, jp: torch.Tensor, batch: dict
) -> dict:
    """The three data_loss components separately (same Jgen-scaled, dimensionless units).

    jn, jp: MSE of face currents / Jgen; T: MSE of terminal current / (J0 * Jgen). All O(1).
    sum(data_terms(...).values()) == data_loss(...).
    """
    jgen = batch["Jgen"]
    jgen_face = jgen.reshape(-1, *([1] * (jn.ndim - 1)))
    j0 = batch.get("J0", _J0)
    return {
        "jn": torch.mean((jn - batch["Jn_face"] / jgen_face) ** 2),
        "jp": torch.mean((jp - batch["Jp_face"] / jgen_face) ** 2),
        "T": torch.mean((T - batch["J_term"] / (j0 * jgen)) ** 2),
    }


def continuity_loss(
    jn_faces: torch.Tensor, jp_faces: torch.Tensor, batch: dict
) -> torch.Tensor:
    """Cell-form continuity residual over resolved cells (n term only).

    Because the hard ansatz enforces j_p = T - j_n with T independent of s,
    (j_p(f_{i+1/2}) - j_p(f_{i-1/2})) + ds_i * RG_i / Gbar equals minus the
    electron residual [(j_n(f_{i+1/2}) - j_n(f_{i-1/2})) - ds_i * RG_i / Gbar].
    Evaluating the n term alone avoids double-counting the identical squared residual.
    """
    del jp_faces  # Redundant by construction: j_p = T - j_n with dT/ds = 0.
    res_n = (jn_faces[..., 1] - jn_faces[..., 0]) - batch["ds"] * (
        batch["RG"] / batch["Gbar"][:, None]
    )
    mask = batch["resolved"]
    if not torch.any(mask):
        return res_n.sum() * 0.0
    return torch.mean(res_n[mask] ** 2)


def terminal_A_cm2(T: torch.Tensor, batch: dict) -> torch.Tensor:
    """Convert dimensionless terminal current T (J_gen units) to A/cm^2."""
    j0 = batch.get("J0", _J0)
    return j0 * batch["Jgen"] * T


def self_test() -> None:
    """Synthetic self-test (no dataset) proving checks can fail (L25)."""
    torch.manual_seed(0)
    # 1. Verify UJNet structural invariants: T independent of s, BCs, flatness.
    net = UJNet(n_in=24, width=32, depth=2).double()
    P = 5
    s1 = torch.linspace(0.0, 1.0, P, dtype=torch.float64)
    s2 = torch.flip(s1, dims=[0])
    x_dev = torch.randn(1, 24, dtype=torch.float64).repeat(P, 1)
    v = torch.full((P,), 0.4, dtype=torch.float64)
    T1, jn1, jp1 = net(s1, x_dev, v)
    T2, _, _ = net(s2, x_dev, v)
    assert torch.max(torch.abs(T1 - T2)).item() == 0.0, "T must be independent of s"
    assert abs(jn1[-1].item()) < 1e-12, "j_n(1) must be 0"
    assert abs(jp1[0].item()) < 1e-12, "j_p(0) must be 0"
    assert torch.max(torch.abs(jn1 + jp1 - T1)).item() < 1e-12, "j_n + j_p must equal T"

    # 2. Verify continuity_loss is ~0 for an exact RG-integrated profile and > 0 when perturbed.
    N = 50
    x = np.linspace(0.0, 1.0, N, dtype=np.float64)
    faces = 0.5 * (x[:-1] + x[1:])
    ds = np.diff(faces)
    gbar = 1.5
    jgen = 2.0
    T_val = 0.8
    rg_int = np.sin(np.pi * x[1:-1]) * 0.5
    jn_f = np.empty(len(faces), dtype=np.float64)
    jn_f[0] = T_val
    jn_f[1:] = T_val + np.cumsum(ds * rg_int / gbar)
    jp_f = T_val - jn_f

    jn_pairs = torch.as_tensor(np.stack((jn_f[:-1], jn_f[1:]), axis=-1)[None], dtype=torch.float64)
    jp_pairs = torch.as_tensor(np.stack((jp_f[:-1], jp_f[1:]), axis=-1)[None], dtype=torch.float64)
    batch = {
        "ds": torch.as_tensor(ds[None], dtype=torch.float64),
        "RG": torch.as_tensor(rg_int[None], dtype=torch.float64),
        "Gbar": torch.as_tensor([gbar], dtype=torch.float64),
        "resolved": torch.ones((1, len(ds)), dtype=torch.bool),
    }
    loss_exact = continuity_loss(jn_pairs, jp_pairs, batch).item()
    assert loss_exact < 1e-24, f"Expected ~0 continuity_loss on exact profile, got {loss_exact}"

    jn_pert = jn_f + 1e-2 * np.sin(2.0 * np.pi * faces)
    jp_pert = T_val - jn_pert
    jn_pert_pairs = torch.as_tensor(np.stack((jn_pert[:-1], jn_pert[1:]), axis=-1)[None], dtype=torch.float64)
    jp_pert_pairs = torch.as_tensor(np.stack((jp_pert[:-1], jp_pert[1:]), axis=-1)[None], dtype=torch.float64)
    loss_pert = continuity_loss(jn_pert_pairs, jp_pert_pairs, batch).item()
    assert loss_pert > 1e-12, f"Expected >0 continuity_loss when perturbed, got {loss_pert}"

    # 3. Verify resolved_mask accepts exact profile and rejects perturbed profile.
    rg_full = np.zeros((1, 1, N), dtype=np.float64)
    rg_full[0, 0, 1:-1] = rg_int
    exact_cache = {
        "x": x[None],
        "Jgen": np.array([jgen]),
        "Gbar": np.array([gbar]),
        "Jn_face": (jn_f * jgen)[None, None, :],
        "Jp_face": (jp_f * jgen)[None, None, :],
        "RG": rg_full,
    }
    assert resolved_mask(exact_cache).all(), "Exact profile should be 100% resolved"
    pert_cache = dict(exact_cache)
    pert_cache["Jn_face"] = (jn_pert * jgen)[None, None, :]
    pert_cache["Jp_face"] = (jp_pert * jgen)[None, None, :]
    assert not resolved_mask(pert_cache).all(), "Perturbed profile must fail resolved_mask"
    print(f"[self_test] PASS (exact={loss_exact:.3e}, perturbed={loss_pert:.3e})")


if __name__ == "__main__":
    self_test()
