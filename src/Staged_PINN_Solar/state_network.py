"""The device-state network of E11-E15: raw outputs (q_phi, q_n, q_p, u) at a point s of a device at a voltage.

Three float32 tanh MLPs (4 hidden layers of 384) share the same inputs, built from the device inputs x (train min-max
parameters and material one-hot, mapped to [-1, 1]), s and V / v_max (mapped to [-1, 1]) and the junction features
s - s_j, |s - s_j| (mapped to [-1, 1]) and tanh((s - s_j) / TAU):

    baseline  -> q_phi        (its other three outputs are unused)
    carrier n -> (q_n, u_n)   carrier p -> (q_p, u_p)        u = (u_n - u_p) / 2

The decoder (`state_decoder`) turns them into phi, phi_n, phi_p, J_n, J_p (r19 Eqs. 34, 44, 45).

The construction order, the parameter names and the unused `baseline.voc_net` head reproduce the lab network that
trained E11-E14 exactly, so the same seed gives the same initial weights (a new arm stays paired with an existing
control run of the same seed) and every E11-E14 checkpoint loads with strict=True.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

__provenance__ = {
    "revision": "research-concept-entrenamiento-por-etapas-de-una-pinn-no-lineal-para-el-model-r19.md",
    "sections": ["10"],
    "equations": ["34"],
    "invariants": [
        "network_inputs_are_mapped_to_unit_interval_and_junction_features",
        "carrier_heads_start_from_baseline_rows",
        "same_seed_gives_same_initial_weights",
        "raw_outputs_are_phi_qn_qp_and_half_difference",
    ],
}

WIDTH, DEPTH = 384, 4
TAU = 0.03                 # width of the tanh junction feature, in units of s


def mlp(n_in: int, width: int, depth: int, n_out: int) -> nn.Sequential:
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.Tanh()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def features(s, x, vin):
    """Network input: [2s-1, 2x_dev-1, 2 vin-1, s-s_j, 2|s-s_j|-1, tanh((s-s_j)/TAU)]; x carries s_j last."""
    ds = s - x[:, -1]
    return torch.cat((2 * s[:, None] - 1, 2 * x[:, :-1] - 1, 2 * vin[:, None] - 1,
                      ds[:, None], 2 * ds.abs()[:, None] - 1, torch.tanh(ds / TAU)[:, None]), 1)


class _Baseline(nn.Module):
    def __init__(self, n_x: int, width: int, depth: int):
        super().__init__()
        n_dev = n_x - 1
        self.profile = mlp(n_dev + 2, width, depth, 4)          # replaced below; kept for the seed sequence
        self.voc_net = mlp(n_dev, width, max(2, depth // 2), 1)  # unused head (checkpoint and seed compatibility)
        self.profile = mlp(n_dev + 5, width, depth, 4)

    def forward(self, s, x, vin):
        return self.profile(features(s, x, vin))


class _Carrier(nn.Module):
    """Copy of the baseline profile whose last layer keeps the rows (channel, +-3): outputs (q_channel, +-u)."""

    def __init__(self, baseline: _Baseline, channel: int):
        super().__init__()
        self.profile = copy.deepcopy(baseline.profile)
        old = self.profile[-1]
        self.profile[-1] = nn.Linear(old.in_features, 2, device=old.weight.device)
        sign = 1 if channel == 1 else -1
        with torch.no_grad():
            self.profile[-1].weight.copy_(torch.stack((old.weight[channel], sign * old.weight[3])))
            self.profile[-1].bias.copy_(torch.stack((old.bias[channel], sign * old.bias[3])))

    def forward(self, s, x, vin):
        return self.profile(features(s, x, vin))


class StateNetwork(nn.Module):
    def __init__(self, n_x: int, width: int = WIDTH, depth: int = DEPTH):
        super().__init__()
        self.baseline = _Baseline(n_x, width, depth)
        self.carriers = nn.ModuleList(_Carrier(self.baseline, c) for c in (1, 2))

    def raw(self, s, x, vin):
        """[P, 4] = (q_phi, q_n, q_p, u) at P points (s, x row, vin), float32."""
        phi = self.baseline(s, x, vin)[:, 0]
        qn, un = self.carriers[0](s, x, vin).unbind(-1)
        qp, up = self.carriers[1](s, x, vin).unbind(-1)
        return torch.stack((phi, qn, qp, (un - up) / 2), -1)

    def raw_grid(self, s, x, vin):
        """[M, S, 4] for M states, S points each: s [M, S] (any float dtype), x [M, n_x], vin [M]."""
        x_grid = x[:, None, :].expand(-1, s.shape[1], -1).flatten(0, 1)
        v_grid = vin[:, None].expand_as(s).flatten()
        return self.raw(s.float().flatten(), x_grid, v_grid).reshape(*s.shape, -1)

    def trained_parameters(self):
        """Parameters that receive a gradient (the unused voc_net head is excluded)."""
        return [p for n, p in self.named_parameters() if not n.startswith("baseline.voc_net.")]
