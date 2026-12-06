"""Probe (operator 2026-12-05): E12 `all` with the seed that exploded in E14 (seed 2), the whole network in float64.

Runs e12_una_continuidad.main unchanged except for three things:
  1. the network is converted to float64 right after it is built (same seed, so the same initial weights, cast
     exactly) and every module casts its floating inputs to float64, so no layer runs in float32;
  2. the training loop stops after --stop-after epochs while the lr schedule stays the 500-epoch one
     (1-epoch warm-up, cosine), so the first epochs see exactly the lr of the E14 run;
  3. the total gradient norm returned by clip_grad_norm_ (before clipping) is recorded and printed per epoch
     (max, median, non-finite count); recording it does not change the update.
Same data, batches, physics points, loss, weights and clipping as E14 `all` seed 2. Compare with
E14_curva_completa/all/seed_2/history.json (float32).
usage: sonda_float64.py --stop-after 15 --seed 2 --scales-from <history.json> --out <new dir>
"""
from __future__ import annotations

import builtins
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e12_una_continuidad as E  # noqa: E402


def _to64(x):
    return x.double() if isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != torch.float64 else x


def _cast_inputs(_module, args, kwargs):
    return tuple(_to64(a) for a in args), {k: _to64(v) for k, v in kwargs.items()}


_joint = E.v20.JointPair


def joint_float64(*a, **kw):
    model = _joint(*a, **kw).double()
    for m in model.modules():
        m.register_forward_pre_hook(_cast_inputs, with_kwargs=True)
    print("PROBE: network converted to float64 (" + ", ".join(sorted({str(p.dtype) for p in model.parameters()})) + ")",
          flush=True)
    return model


NORMS: list[float] = []
_clip = torch.nn.utils.clip_grad_norm_


def clip_recording(params, max_norm, *a, **kw):
    total = _clip(params, max_norm, *a, **kw)
    NORMS.append(float(total))
    return total


def norm_summary(epoch):
    if not NORMS:
        return
    finite = sorted(v for v in NORMS if math.isfinite(v))
    bad = len(NORMS) - len(finite)
    med = finite[len(finite) // 2] if finite else float("nan")
    top = finite[-1] if finite else float("nan")
    print(f"PROBE epoch {epoch} grad norm before clip: max {top:.3e} median {med:.3e} non-finite {bad}/{len(NORMS)}",
          flush=True)
    NORMS.clear()


def main():
    stop = None
    argv = sys.argv[1:]
    if "--stop-after" in argv:
        i = argv.index("--stop-after")
        stop = int(argv[i + 1])
        del argv[i:i + 2]
    if not stop or stop < 1:
        raise SystemExit("usage: sonda_float64.py --stop-after N [e12_una_continuidad options]")
    if "--epochs" in argv:
        raise SystemExit("--epochs is fixed at 500 so the lr schedule matches E14; use --stop-after")

    def limited_range(start, end):
        for epoch in builtins.range(start, min(end, start + stop)):
            if epoch > start:
                norm_summary(epoch - 1)
            yield epoch
        norm_summary(min(end, start + stop) - 1)

    E.v20.JointPair = joint_float64
    torch.nn.utils.clip_grad_norm_ = clip_recording
    E.range = limited_range
    sys.argv = [sys.argv[0]] + argv
    print(f"PROBE float64: stop after {stop} epochs of the 500-epoch schedule", flush=True)
    E.main()


if __name__ == "__main__":
    main()
