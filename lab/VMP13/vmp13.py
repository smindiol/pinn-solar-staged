"""VMP13: VMP11 with interface-centred inputs to the profile net (council VMP12 r1/res proposal), plus an interface
criterion logged at every evaluation (operator 2026-11-20: "que se muestre un criterio de que tanto vaya fallando en el
centro con respecto ahora y ver si esta mejorando").

--features on : profile net inputs = VMP11 inputs + [s - s_j, 2|s - s_j| - 1, tanh((s - s_j)/0.03)], s_j = N_D sign
               change of the device (deterministic from the configuration). s_j is carried as one extra LAST column of
               data.x; the V_mp head and the device inputs ignore it (they see x[:, :-1] exactly as in VMP11).
--features off: VMP11 network unchanged (control at the same budget).
Loss weights are uniform (no VMP12 weighting, LESSONS L28). Training, lambdas x m, hard contacts, evaluation: VMP11.

Interface criterion (every eval, all val devices, profiles at stored voltage idx[d, 6] as VMP11/predict.py):
NRMSE = RMSE(pred - dPV) / std(dPV profile), interface |s - s_j| <= 0.1 and bulk, median over devices, for phi, phi_n,
phi_p, Jn, Jp; printed with the ratio to the VMP11 value of the same arm (VMP12/runs/compare12.json, 195 devices)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VMP11"))
import vmp11 as v11  # noqa: E402

v10, v6, v5, v4, v3 = v11.v10, v11.v6, v11.v5, v11.v6.v4, v11.v3
HALF, TAU = 0.10, 0.03
VARS = ("phi", "phi_n", "phi_p", "Jn", "Jp")
# VMP11 best.pt, 195 val devices, median NRMSE (VMP12/runs/compare12.json, "a" side): (interface, bulk)
REF = {"data": {"phi": (0.01777, 0.004219), "phi_n": (0.1999, 0.1227), "phi_p": (0.0250, 0.02109),
                "Jn": (0.01074, 0.006708), "Jp": (0.01037, 0.006732)},
       "phys": {"phi": (0.01484, 0.003065), "phi_n": (0.1612, 0.1110), "phi_p": (0.02389, 0.02348),
                "Jn": (0.008478, 0.006547), "Jp": (0.008601, 0.00669)}}
ARM = {"name": None}


def junctions(B):
    """s_j per device: midpoint of the single N_D sign change (fails loudly if a device has 0 or 2+)."""
    nd, s = B.ND, B.S
    flip = torch.sign(nd[:, 1:]) != torch.sign(nd[:, :-1])
    n = flip.sum(1)
    if not bool((n == 1).all()):
        raise ValueError(f"expected one N_D sign change per device, got counts {sorted(set(n.tolist()))}")
    i = flip.float().argmax(1)
    r = torch.arange(s.shape[0], device=s.device)
    return (s[r, i] + s[r, i + 1]) / 2


class Data13(v5.Data5):
    """Data5 with s_j appended as the last column of x (read only by Net13)."""

    def __init__(self, devs, device):
        super().__init__(devs, device)
        self.sj = junctions(self.B)
        self.x = torch.cat((self.x, self.sj.to(self.x.dtype)[:, None]), 1)


class Net13(v6.VMP6Net):
    """VMP6Net whose profile net also sees s - s_j, |s - s_j| and tanh((s - s_j)/TAU); x carries s_j last."""

    def __init__(self, n_x, width=384, depth=4):
        super().__init__(n_x - 1, width, depth)
        self.profile = v4.mlp(n_x - 1 + 2 + 3, width, depth, 4)

    def voc(self, x):
        return super().voc(x[:, :-1])

    def raw(self, s, x, vin):
        ds = s - x[:, -1]
        return self.profile(torch.cat((2 * s[:, None] - 1, 2 * x[:, :-1] - 1, 2 * vin[:, None] - 1,
                                       ds[:, None], 2 * ds.abs()[:, None] - 1, torch.tanh(ds / TAU)[:, None]), 1))


@torch.no_grad()
def interface_eval(model, data, st, chunk=40):
    B, D = data.B, data.B.D
    sj = junctions(B)
    acc = {k: {"interface": [], "bulk": [], "all": []} for k in VARS}
    for a in range(0, D, chunk):
        ids = torch.arange(a, min(a + chunk, D), device=data.x.device)
        k0 = data.idx[ids, 6]
        pot, Jn, Jp, _, _, _ = v10.state8(model, data, ids, B.V[ids, k0], st)
        pred = {"phi": pot[0], "phi_n": pot[1], "phi_p": pot[2], "Jn": Jn, "Jp": Jp}
        stored = {"phi": B.POT[ids, k0, :, 0], "phi_n": B.POT[ids, k0, :, 1], "phi_p": B.POT[ids, k0, :, 2],
                  "Jn": B.JN[ids, k0], "Jp": B.JP[ids, k0]}
        for k in VARS:
            x = B.S[ids] if k.startswith("phi") else data.sf[ids]
            y = stored[k].double()
            e2 = (pred[k].double() - y) ** 2
            sd = y.std(-1, unbiased=False)
            near = (x - sj[ids, None]).abs() <= HALF
            for reg, msk in (("interface", near), ("bulk", ~near), ("all", torch.ones_like(near))):
                acc[k][reg].append((((e2 * msk).sum(-1) / msk.sum(-1)).sqrt() / sd).cpu())
    return {k: {reg: float(np.median(torch.cat(v).numpy())) for reg, v in r.items()} for k, r in acc.items()}


_evaluate11, _metrics_line = v11.evaluate11, v11.metrics_line


def evaluate13(model, data, st, chunk=40):
    ev = _evaluate11(model, data, st, chunk)
    ev["interface"] = interface_eval(model, data, st, chunk)
    return ev


def metrics_line13(ev, start):
    ref = REF[ARM["name"]]
    it = ev["interface"]
    parts = " ".join(f"{k} {it[k]['interface']:.4f} (x{it[k]['interface'] / ref[k][0]:.2f})" for k in VARS)
    bulk = " ".join(f"{k} {it[k]['bulk']:.4f} (x{it[k]['bulk'] / ref[k][1]:.2f})" for k in VARS)
    return _metrics_line(ev, start) + f" | IFACE NRMSE {parts} | BULK NRMSE {bulk} (x = ratio to VMP11 {ARM['name']})"


def main():
    features = "--features" in sys.argv and sys.argv[sys.argv.index("--features") + 1] == "on"
    if "--features" in sys.argv:
        i = sys.argv.index("--features")
        del sys.argv[i:i + 2]
    ARM["name"] = sys.argv[sys.argv.index("--arm") + 1]
    print(f"[VMP13] interface-centred inputs {'ON' if features else 'OFF (control)'} (tanh scale {TAU}); "
          f"uniform loss weights; interface criterion |s - s_j| <= {HALF} vs VMP11 {ARM['name']} (195 val devices)",
          flush=True)
    print("[VMP13] VMP11 reference NRMSE (interface / bulk): "
          + " ".join(f"{k} {i:.4f}/{b:.4f}" for k, (i, b) in REF[ARM["name"]].items()), flush=True)
    if features:
        v5.Data5 = Data13          # vmp11.main builds data and model through these module attributes at call time
        v6.VMP6Net = Net13
    v11.evaluate11 = evaluate13
    v11.metrics_line = metrics_line13
    v11.main()


if __name__ == "__main__":
    main()
