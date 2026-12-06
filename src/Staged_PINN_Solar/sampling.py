"""Points where the physics residuals are evaluated (proposal r19, Section 11).

Per training state, SAMPLES = 200 grid indices in 0..N-2 (a node index i and the face i, i + 1 share it):
the CONTACT_EACH = 5 first and 5 last always, then CENTRE = 50 % of the remaining 190 inside the transition zone
around the junction and the rest split evenly between the two sides (a side's unused quota goes back to the zone).
The transition zone is the contiguous node interval containing the junction nodes where |phi'| >= ALPHA max|phi'| on
the stored state (phi' the second-order finite-difference derivative of deltapv's grid).
"""

from __future__ import annotations

import numpy as np
import torch

from .dpv_set import N, DeviceSet

__provenance__ = {
    "revision": "research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r20.md",
    "sections": ["11"],
    "equations": [],
    "invariants": [
        "junction_nodes_bracket_the_junction",
        "transition_zone_contains_the_junction",
        "draw_returns_two_hundred_sorted_indices_with_contacts",
        "draw_quota_is_half_zone_and_sides_split",
    ],
}

SAMPLES, CONTACT_EACH, CENTRE, ALPHA = 200, 5, 0.5, 0.01
ZONE_CHUNK = 400


def junction_nodes(data: DeviceSet, d):
    """(last node left of s_j, first node right of it) per device d."""
    s, sj = data.B.S[d], data.sj[d][:, None]
    left = (s < sj).sum(1) - 1
    return left, left + 1


def node_derivative(u, x):
    """Second-order finite-difference d u / dx at every node of a non-uniform grid (one-sided at the ends)."""
    h = x.diff(dim=1)
    D = u.diff(dim=1) / h
    node = torch.empty_like(u)
    node[:, 1:-1] = (h[:, :-1] * D[:, 1:] + h[:, 1:] * D[:, :-1]) / (h[:, :-1] + h[:, 1:])
    node[:, 0] = D[:, 0] - h[:, 0] * (D[:, 1] - D[:, 0]) / (h[:, 0] + h[:, 1])
    node[:, -1] = D[:, -1] + h[:, -1] * (D[:, -1] - D[:, -2]) / (h[:, -1] + h[:, -2])
    return node


def zone_hull(dphi, jl, jr, alpha=ALPHA):
    """Contiguous node interval [lo, hi] containing jl..jr where |phi'| >= alpha max|phi'|."""
    a = np.abs(dphi)
    keep = a >= alpha * np.nanmax(a)
    lo, hi = int(jl), int(jr)
    while lo > 0 and keep[lo - 1]:
        lo -= 1
    while hi < len(a) - 1 and keep[hi + 1]:
        hi += 1
    return lo, hi


def transition_zones(data: DeviceSet):
    """(lo, hi) node bounds of the transition zone of every window state (rows of data.d, data.k)."""
    B, dev = data.B, data.d.device
    jl, _ = junction_nodes(data, data.d)
    jln = jl.cpu().numpy()
    n = len(jln)
    lo = np.empty(n, dtype=np.int64); hi = np.empty_like(lo)
    for rows in np.array_split(np.arange(n), max(1, n // ZONE_CHUNK)):
        t = torch.as_tensor(rows, device=dev)
        d, k = data.d[t], data.k[t]
        dphi = node_derivative(B.POT[d, k, :, 0].double(), B.XD[d].double()).cpu().numpy()
        for j, r in enumerate(rows):
            lo[r], hi[r] = zone_hull(dphi[j], jln[r], jln[r] + 1)
    return torch.as_tensor(lo, device=dev), torch.as_tensor(hi, device=dev)


def draw(lo, hi, rows, gen):
    """[M, SAMPLES] sorted indices in 0..N-2 for the window states `rows`; zone bounds lo, hi per state."""
    M, F = len(rows), N - 1
    idx = torch.arange(F, device=rows.device)[None]
    contact = (idx < CONTACT_EACH) | (idx >= F - CONTACT_EACH)
    lo, hi = lo[rows, None], hi[rows, None]
    zone = (idx >= lo) & (idx <= hi) & ~contact
    left, right = (idx < lo) & ~contact, (idx > hi) & ~contact
    free = SAMPLES - 2 * CONTACT_EACH
    nz, nl, nr = zone.sum(1), left.sum(1), right.sum(1)
    qz = torch.clamp(torch.full_like(nz, round(CENTRE * free)), max=nz)
    rest = free - qz
    ql = torch.minimum(nl, rest // 2)
    qr = torch.minimum(nr, rest - ql)
    ql = torch.minimum(nl, rest - qr)
    qz = torch.minimum(nz, free - ql - qr)
    key = torch.rand(M, F, device=rows.device, generator=gen)
    sel = contact.expand(M, -1).clone()
    for mask, quota in ((zone, qz), (left, ql), (right, qr)):
        rank = torch.where(mask, key, torch.full_like(key, 2.)).argsort(1).argsort(1)
        sel |= mask & (rank < quota[:, None])
    if not bool((sel.sum(1) == SAMPLES).all()):
        raise RuntimeError(f"sampling did not produce {SAMPLES} indices per state")
    return sel.nonzero()[:, 1].view(M, SAMPLES)
