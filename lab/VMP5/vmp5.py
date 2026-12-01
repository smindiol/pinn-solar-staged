"""VMP5 DECISION r1: paired data and discrete-physics arms on base_fixed train/val."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VMP4"))
import vmp4 as v4  # noqa: E402
from Staged_PINN_Solar import pce, weights  # noqa: E402

v3 = v4.v3
K, N = v4.K, v4.N
STEP_V = 0.05
DATA_TERMS = (*v3.DATA_TERMS[:-1], "vmp")


class Data5(v3.Data):
    def __init__(self, devs, device):
        super().__init__(devs, device)
        jt = (v3.J0 * (self.B.JN + self.B.JP).mean(-1)).cpu().numpy()
        labels = [pce.jv_summary(v[:n], j[:n], pin)
                  for v, j, n, pin in zip(self.volts, jt, self.count, self.p_in)]
        self.vmp = np.array([label["vmax"] for label in labels])
        self.pmax_true = np.array([label["pmax"] for label in labels])
        if not np.isfinite(self.vmp).all() or not np.isfinite(self.pmax_true).all():
            raise ValueError("Nonfinite stored maximum-power labels")
        centers = np.array([np.argmin(np.abs(v[:n] - vm))
                            for v, n, vm in zip(self.volts, self.count, self.vmp)])
        idx = centers[:, None] + np.arange(-6, 3)
        if idx.shape != (self.B.D, K) or np.any(idx[:, 0] < 1) or np.any(idx[:, -1] >= self.count):
            raise ValueError("Incomplete stored Vmp window or a window includes zero bias")
        grid_error = max(float(np.abs(v[:n] - STEP_V * np.arange(n)).max())
                         for v, n in zip(self.volts, self.count))
        self.idx = torch.as_tensor(idx, device=device)
        self.window_volts = self.volts[np.arange(self.B.D)[:, None], idx]
        v_min = float(self.B.V[torch.arange(self.B.D, device=device)[:, None], self.idx].min())
        self.window_checks = {"devices": self.B.D, "min_index": int(idx[:, 0].min()),
                              "min_remaining_indices": int((self.count - 1 - idx[:, -1]).min()),
                              "max_grid_error_V": grid_error, "min_bias_kT": v_min}
        if not (grid_error <= 1e-9 and v_min > 0):
            raise ValueError(f"Stored voltage check failed: {self.window_checks}")


def robin5(data, d, Jn0, JpL, v):
    """v4.robin_offsets with cp >= -v + 1e-6, so v + cp s > 0 and the phi_p <= 0 bound holds (judge: the window reaches
    v = 5.80 kT < 6.91 = -log(1e-3), coder report). The clamp is inactive whenever the Robin row is exact; the
    self-test and val_state bc rows show it."""
    cn, cp = v4.robin_offsets(data, d, Jn0, JpL)
    return cn, torch.maximum(cp, -v + 1e-6)


def stored_window(data, ids):
    """Stored contact offsets and broadcastable coordinates for the selected window."""
    d = ids[:, None]
    k = data.idx[ids]
    B = data.B
    cn, cp = robin5(data, d, B.JN[d, k, 0], B.JP[d, k, -1], B.V[d, k])
    return (B.S[ids, None, :], B.PHI0[d, None], B.PHIL[d, None],
            B.V[d, k, None], cn[..., None], cp[..., None])


def encode(pot, s, phi0, phiL, v, cn, cp, st):
    line = phi0 + (phiL + v - phi0) * s
    return ((pot[..., 0] - line) / st.A_phi,
            torch.asinh((pot[..., 1] - cn * (1 - s)) / st.a) / st.sig_n,
            torch.asinh((pot[..., 2] + v + cp * s) / st.a) / st.sig_p)


class Stats5(v4.Stats4):
    def __init__(self, tr, ids):
        super().__init__(tr, ids)
        self.a = v4.A_QF
        self.vmp_mean, self.vmp_std = float(tr.vmp.mean()), float(tr.vmp.std())
        self.pce_std = float(tr.target[:, 0].std())
        self.v_max = float(tr.window_volts.max())
        s, phi0, phiL, v, cn, cp = stored_window(tr, ids)
        pot = tr.B.POT[ids[:, None], tr.idx[ids]]
        _, zn, zp = encode(pot, s, phi0, phiL, v, cn, cp, self)
        self.Zn = 1.1 * float(zn.abs().max())
        self.Zp_neg = 1.1 * float(-zp.min())
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.A_phi, self.sig_n, self.sig_p, self.Zn, self.Zp_neg,
                    self.vmp_std, self.pce_std, self.t_std, self.v_max, *self.std.values())):
            raise ValueError("Degenerate train output scales")


def p_positive_bound(s, v, cp, st):
    return torch.asinh((v + cp * s).clamp_min(1e-6) / st.a) / st.sig_p


def scaled_potentials(q, s, v, cp, st):
    q_phi, q_n, q_p = q.double().unbind(-1)
    u = (1 - s) * q_p
    bound = torch.where(u >= 0, p_positive_bound(s, v, cp, st), st.Zp_neg)
    return (4 * s * (1 - s) * q_phi,
            st.Zn * torch.tanh(s * q_n / st.Zn),
            bound * torch.tanh(u / bound))


def decode(q, s, phi0, phiL, v, cn, cp, st):
    z_phi, zn, zp = scaled_potentials(q, s, v, cp, st)
    line = phi0 + (phiL + v - phi0) * s
    return [line + st.A_phi * z_phi,
            cn * (1 - s) + st.a * torch.sinh(st.sig_n * zn),
            -v - cp * s + st.a * torch.sinh(st.sig_p * zp)]


def data_terms(model, data, st, ids, points, gen):
    B = data.B
    shape = (len(ids), K, points)
    ni = torch.randint(N, shape, generator=gen, device=ids.device)
    fi = torch.randint(N - 1, shape, generator=gen, device=ids.device)
    d, k = ids[:, None, None], data.idx[ids][..., None]
    sn = B.S[d, ni]
    s = torch.cat((sn, data.sf[d, fi]), dim=-1)
    x = data.x[ids][:, None, None, :].expand(-1, K, 2 * points, -1)
    vin = v3.v_in(data, d, k, st)
    q, jn, jp, _ = model(s.flatten().float(), x.reshape(-1, x.shape[-1]),
                         vin.expand_as(s).flatten(), st.t_mean, st.t_std)
    _, phi0, phiL, v, cn, cp = stored_window(data, ids)
    target = encode(B.POT[d, k, ni], sn, phi0, phiL, v, cn, cp, st)
    pred = scaled_potentials(q.reshape(*s.shape, 3)[..., :points, :], sn, v, cp, st)
    terms = {name: (p - t).square().mean()
             for name, p, t in zip(DATA_TERMS[:3], pred, target)}

    jgen = data.jgen[d]
    for name, current, stored in (("jn", jn, B.JN), ("jp", jp, B.JP)):
        pred_z = (current.reshape_as(s)[..., points:] - st.mean[name]) / st.std[name]
        target_z = (stored[d, k, fi] / jgen - st.mean[name]) / st.std[name]
        terms[name] = (pred_z - target_z.float()).square().mean()
    t_ref = (B.JN[d[..., 0], k[..., 0]] + B.JP[d[..., 0], k[..., 0]]).mean(-1) / jgen[..., 0]
    x_terminal = data.x[ids, None, :].expand(-1, K, -1).reshape(-1, data.x.shape[-1])
    t_pred_z = model.terminal(x_terminal, vin.flatten(), 0.0, 1.0).reshape_as(t_ref)
    terms["T"] = (t_pred_z - ((t_ref - st.t_mean) / st.t_std).float()).square().mean()
    vmp_z = torch.as_tensor((data.vmp[ids.cpu().numpy()] - st.vmp_mean) / st.vmp_std,
                            dtype=torch.float32, device=ids.device)
    terms["vmp"] = (model.voc(data.x[ids]).squeeze(-1) - vmp_z).square().mean()
    return terms


def predict_state5(model, data, d, k, st, q_scale=1):
    B = data.B
    x, vin = data.x[d], v3.v_in(data, d, k, st)
    sn, sf = B.S[d], data.sf[d]
    s = torch.cat((sn, sf), dim=-1)
    x_grid = x[:, None, :].expand(-1, s.shape[1], -1)
    q, jn, jp, _ = model(s.flatten().float(), x_grid.reshape(-1, x.shape[-1]),
                         vin[:, None].expand_as(s).flatten(), st.t_mean, st.t_std)
    q = q.reshape(*s.shape, 3)[:, :N] * q_scale
    jgen = data.jgen[d, None]
    Jn = jn.reshape_as(s)[:, N:].double() * jgen
    Jp = jp.reshape_as(s)[:, N:].double() * jgen
    cn, cp = robin5(data, d, Jn[:, 0], Jp[:, -1], B.V[d, k])
    pot = decode(q, sn, B.PHI0[d, None], B.PHIL[d, None], B.V[d, k, None],
                 cn[:, None], cp[:, None], st)
    return pot, Jn, Jp


def state_residuals(data, d, k, pot, Jn, Jp):
    return v3.phys_residuals(phi=pot[0], phin=pot[1], phip=pot[2], Jn=Jn, Jp=Jp,
                             **v3.state_args(data, d, k))


def window_states(data, ids):
    return ids[:, None].expand(-1, K).flatten(), data.idx[ids].flatten()


def physics_terms(model, data, st, ids):
    d, k = window_states(data, ids)
    r = state_residuals(data, d, k, *predict_state5(model, data, d, k, st))
    return {name: torch.log1p(r[name].square()).mean() for name in v3.PHYS_TERMS}


def window_power(volts, current_acm2, p_in):
    if not np.isfinite(current_acm2).all():
        raise FloatingPointError("Nonfinite terminal current on the evaluation window")
    power = np.array([pce.calc_pmax(v, j * 1e4)[0] for v, j in zip(volts, current_acm2)])
    if not np.isfinite(power).all():
        raise FloatingPointError("Nonfinite maximum power on the evaluation window")
    return power, power / p_in


def r2(pred, target):
    centered = np.square(target - target.mean()).sum()
    return float(1 - np.square(pred - target).sum() / centered) if centered > 0 else None


@torch.no_grad()
def evaluate5(model, data, st):
    def predict_window(volts):
        x = data.x[:, None, :].expand(-1, K, -1).reshape(-1, data.x.shape[-1])
        vin = torch.as_tensor(volts / st.v_max, dtype=x.dtype, device=x.device).flatten()
        t = model.terminal(x, vin, st.t_mean, st.t_std).double().reshape(-1, K)
        current = (v3.J0 * data.jgen[:, None] * t).cpu().numpy()
        return window_power(volts, current, data.p_in)

    vmp_hat = model.voc(data.x).squeeze(-1).double().cpu().numpy() * st.vmp_std + st.vmp_mean
    if not np.isfinite(vmp_hat).all():
        raise FloatingPointError("Nonfinite Vmp prediction")
    lo = np.maximum(1, np.rint(vmp_hat / STEP_V) - 6)
    volts = (lo[:, None] + np.arange(K)) * STEP_V
    pmax_hat, pce_hat = predict_window(volts)
    _, pce_oracle = predict_window(data.window_volts)

    pce_ref = data.target[:, 0]
    err_pp = (pce_hat - pce_ref) * v3.UNIT["pce"]
    return {"pce": {"mae": float(np.abs(err_pp).mean()), "bias": float(err_pp.mean()),
                    "r2": r2(pce_hat, pce_ref)},
            "vmp": {"mae": float(np.abs(vmp_hat - data.vmp).mean() * 1e3)},
            "pmax": {"r2": r2(pmax_hat, data.pmax_true)},
            "oracle_pce_mae": float(np.abs(pce_oracle - pce_ref).mean() * v3.UNIT["pce"])}


@torch.no_grad()
def self_test(tr, va, st, log):
    report = {"windows": {"train": tr.window_checks, "val": va.window_checks}}

    def record(name, value):
        report[name] = value
        log(f"[self_test] {name} {json.dumps(value)}")

    record("windows", report["windows"])
    record("scales", st.as_dict())
    B = tr.B
    ids = torch.arange(B.D, device=B.S.device)
    s, phi0, phiL, v, cn, cp = stored_window(tr, ids)
    d, k = ids[:, None], tr.idx
    znames = ("phi", "phi_n", "phi_p")
    pot = B.POT[d, k]
    z = encode(pot, s, phi0, phiL, v, cn, cp, st)
    target_std = {name: float(t.std()) for name, t in zip(znames, z)}
    jgen = tr.jgen[:, None, None]
    for name, ref in (("jn", B.JN), ("jp", B.JP)):
        target_std[name] = float(((ref[d, k] / jgen - st.mean[name]) / st.std[name]).std())
    t_ref = (B.JN[d, k] + B.JP[d, k]).mean(-1) / jgen[..., 0]
    target_std["T"] = float(((t_ref - st.t_mean) / st.t_std).std())
    target_std["vmp"] = float(((tr.vmp - st.vmp_mean) / st.vmp_std).std())
    record("target_std", target_std)
    if not all(0.5 <= value <= 2 for value in target_std.values()):
        raise ValueError(f"Train targets outside the required scale: {target_std}")

    errors = torch.zeros(3, dtype=torch.float64, device=B.S.device)
    for part in ids.split(32):
        sp, p0, pL, vp, cnp, cpp = stored_window(tr, part)
        z_phi, zn, zp = (t[part] for t in z)
        bp = torch.where(zp >= 0, p_positive_bound(sp, vp, cpp, st), st.Zp_neg)
        q = torch.stack((
            z_phi / (4 * sp * (1 - sp)).clamp_min(1e-300),
            st.Zn * torch.atanh(torch.where(sp > 0, zn / st.Zn, 0.0)) / sp.clamp_min(1e-300),
            bp * torch.atanh(torch.where(sp < 1, zp / bp, 0.0)) / (1 - sp).clamp_min(1e-300),
        ), dim=-1)
        q[..., 0] = torch.where((sp > 0) & (sp < 1), q[..., 0], 0.0)
        decoded = torch.stack(decode(q, sp, p0, pL, vp, cnp, cpp, st), dim=-1)
        errors = torch.maximum(errors, (decoded - pot[part]).abs().amax(dim=(0, 1, 2)))
    round_trip = dict(zip(znames, errors.tolist()))
    record("round_trip_max_kT", round_trip)
    if not all(value <= 1e-4 for value in round_trip.values()):
        raise ValueError(f"Stored-state round trip failed: {round_trip}")
    del pot, z

    if not (torch.allclose(tr.sf[:, 0], torch.full_like(ids, v4.F0, dtype=B.S.dtype))
            and torch.allclose(tr.sf[:, -1], torch.full_like(ids, v4.FL, dtype=B.S.dtype))):
        raise ValueError("Stored contact faces differ from the VMP4 ansatz locations")
    torch.manual_seed(1)
    probe = v4.VMP4Net(tr.x.shape[1], 32, 2).to(B.S.device)
    dd, kk = window_states(tr, ids[:8])
    for scale in (1, 3, 30):
        state = predict_state5(probe, tr, dd, kk, st, q_scale=scale)
        rows = state_residuals(tr, dd, kk, *state)["bc"].abs().amax(0).tolist()
        max_phi_p = float(state[0][2].max())
        record(f"random_q_x{scale}", {"bc_rows_max_abs": rows, "max_phi_p_kT": max_phi_p})
        if not all(row < 1e-6 for row in rows) or not max_phi_p <= 1e-9:
            raise ValueError(f"Random-network constraints failed at scale {scale}")

    oracle_errors = {}
    for split, data in (("train", tr), ("val", va)):
        d = torch.arange(data.B.D, device=data.x.device)[:, None]
        k = data.idx
        current = v3.J0 * (data.B.JN[d, k] + data.B.JP[d, k]).mean(-1)
        _, efficiency = window_power(data.window_volts, current.cpu().numpy(), data.p_in)
        oracle_errors[split] = float(np.abs(efficiency - data.target[:, 0]).max() * v3.UNIT["pce"])
    record("stored_oracle_max_error_pp", oracle_errors)
    if not all(value < 0.002 for value in oracle_errors.values()):
        raise ValueError(f"Stored-window PCE check failed: {oracle_errors}")

    floor = v3.physics_report(tr, st, None)
    record("train_physics_floor", floor)
    limits = {"cont": 1e-3, "pois": 1e-6, "sg": 1e-6, "bc": 1e-3}
    if not all(floor[name]["p95"] <= limits[name] for name in v3.PHYS_TERMS):
        raise ValueError(f"Stored physics floor exceeds VMP4 limits: {floor}")
    return report


def fit(args, tr, va, st, log):
    torch.manual_seed(args.seed)
    model = v4.VMP4Net(tr.x.shape[1], 384, 4).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=7.35e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=7.35e-4 * 0.02)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    order = torch.empty(0, dtype=torch.long, device=args.device)
    lam = {}
    best, history = math.inf, []
    start = time.monotonic()

    for step in range(args.steps):
        while order.numel() < args.batch:
            order = torch.cat((order, torch.randperm(tr.B.D, generator=gen, device=args.device)))
        ids, order = order[:args.batch], order[args.batch:]
        terms = data_terms(model, tr, st, ids, args.points, gen)
        physics_on = args.arm == "phys" and step >= args.phys_start
        if physics_on:
            terms.update(physics_terms(model, tr, st, ids[:args.phys_dev]))
        if not all(torch.isfinite(torch.stack(tuple(terms.values()))).tolist()):
            raise FloatingPointError(f"Nonfinite loss term at step {step + 1}")

        calibrate_physics = physics_on and (step - args.phys_start) % 200 == 0
        if step == 0 or calibrate_physics:
            gradients = weights.term_gradients(terms, model.parameters())
            norm = {name: float(np.linalg.norm(grad.astype(np.float64))) for name, grad in gradients.items()}
            if not all(math.isfinite(value) for value in norm.values()):
                raise FloatingPointError(f"Nonfinite gradient norm at step {step + 1}: {norm}")
            if step == 0:
                ref = float(np.mean([norm[name] for name in DATA_TERMS]))
                lam.update({name: ref / norm[name] if norm[name] > 0 else 1.0 for name in DATA_TERMS})
            if calibrate_physics:
                ref = float(np.mean([lam[name] * norm[name] for name in DATA_TERMS]))
                lam.update({name: ref / norm[name] if norm[name] > 0 else 0.0 for name in v3.PHYS_TERMS})

        loss = sum(lam[name] * term for name, term in terms.items())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()

        done = step + 1
        if done % args.eval_every == 0 or done == args.steps:
            model.eval()
            val = evaluate5(model, va, st)
            model.train()
            score = val["pce"]["mae"] / (v3.UNIT["pce"] * st.pce_std) + 0.2 * val["vmp"]["mae"] / (1e3 * st.vmp_std)
            eligible = done >= args.phys_start
            improved = eligible and score < best
            if improved:
                best = score
                torch.save({"model": model.state_dict(), "step": done, "stats": st.as_dict()}, args.out / "best.pt")
            losses = {name: float(term.detach()) for name, term in terms.items()}
            history.append({"step": done, "score": score, "eligible": eligible, "losses": losses,
                            "lambdas": dict(lam), "val": val})
            log(f"[{args.arm}] step {done}/{args.steps} score={score:.5g} "
                f"PCE_MAE_pp={val['pce']['mae']:.5g} Vmp_MAE_mV={val['vmp']['mae']:.5g} "
                f"oracle_PCE_MAE_pp={val['oracle_pce_mae']:.5g} "
                + " ".join(f"{name}={value:.3g}" for name, value in losses.items())
                + f" ({time.monotonic() - start:.0f}s)" + (" best" if improved else ""))

    (args.out / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get(
        "DPV_BASE_FIXED", str(Path.home() / "smindiola/data/base_fixed"))))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("data", "phys"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and args.epochs < 300:
        parser.error("evaluated runs require at least 300 epochs")

    args.batch, args.points, args.phys_dev = 64, 96, 16
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "log.txt").open("a", buffering=1) as log_file:
        def log(message):
            print(message, flush=True)
            print(message, file=log_file, flush=True)

        devs, specs = v3.load_split(args.data, "train")
        tr = Data5(devs, args.device)
        del devs
        va = Data5(v3.load_split(args.data, "val", specs)[0], args.device)
        st = Stats5(tr, torch.arange(tr.B.D, device=args.device))
        args.steps = 60 if args.smoke else math.ceil(args.epochs * tr.B.D / args.batch)
        args.eval_every = 30 if args.smoke else 500
        args.phys_start = args.steps // 3
        config = {**vars(args), "out": str(args.out), "data": str(args.data),
                  "n_train": tr.B.D, "n_val": va.B.D, "width": 384, "depth": 4,
                  "lr": 7.35e-4, "clip": 1.0}
        log(json.dumps(config))
        checks = self_test(tr, va, st, log)
        model = fit(args, tr, va, st, log)
        best = torch.load(args.out / "best.pt", map_location=args.device)
        model.load_state_dict(best["model"])
        model.eval()
        max_phi_p = -math.inf

        def report_prediction(*pred_args):
            nonlocal max_phi_p
            state = predict_state5(*pred_args)
            max_phi_p = max(max_phi_p, float(state[0][2].max()))
            return state

        val_state = v4.state_report(model, va, st, pred=report_prediction)
        val_state["max_phi_p_kT"] = max_phi_p
        results = {"config": config, "best_step": best["step"], "self_test": checks,
                   "val": evaluate5(model, va, st), "val_state": val_state}
        (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        log(f"[{args.arm}] complete best_step={best['step']} results={args.out / 'results.json'}")


if __name__ == "__main__":
    main()
