"""Piloto pareado de VMP22 con supervisión MSE de perfiles y derivadas."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NIGHTLAB = Path(os.environ.get("VMP_NIGHTLAB", HERE.parent))
sys.path.insert(0, str(NIGHTLAB / "VMP20"))
sys.path.insert(0, str(NIGHTLAB / "VMP22"))
sys.path.insert(0, str(HERE))
import vmp20 as v20
import campaign as v22

v18, v13, v10, v6, v5, v3 = (v20.v18, v20.v13, v20.v10, v20.v6, v20.v5, v20.v3)
dd = v3.dd
from cpts import FixedRef, data_m

FIELDS = ("phi", "phi_n", "phi_p", "Jn", "Jp")
COMMON = ("poisson", "continuidad_n", "continuidad_p")
SG_KEYS = {"poisson": "poisson", "continuidad_n": "continuidad_n",
           "continuidad_p": "continuidad_p", "transporte_n": "sg_n", "transporte_p": "sg_p"}
CONTACTS = ("phi_izq", "phi_der", "Jn_der", "Jp_izq", "robin_n", "robin_p")
SPLITS = {"train": 1566, "val": 195, "test": 196}
BATCH = v20.BATCH
MICRO_STATES = 8


def split_refs(root, split):
    path = root / f"base_fixed_{split}.h5"
    with h5py.File(path, "r") as file:
        if file.attrs["split_sha256"] != v18.SPLIT_SHA or file.attrs["split"] != split:
            raise ValueError(f"Partición inesperada: {path}")
        refs = [FixedRef(uid, material, str(g.attrs["origin"]), path, int(g.attrs["n_voltajes"]))
                for material, group in file.items() for uid, g in group.items()]
        rows = [{name: float(file[ref.uid].attrs[name]) for name, _ in data_m.XI_PARAMS}
                for ref in refs] if split == "train" else None
    return refs, rows


def load_data(refs, specs, device):
    devs = []
    for ref in refs:
        dev = data_m.load_device(ref, specs)
        devs.append((ref, dev, dd.cell_from_device(dev, ref.material, v3.SC)))
    data = v13.Data13(devs, device)
    d = torch.arange(data.B.D, device=device)
    data.d = d[:, None].expand_as(data.idx).flatten()
    data.k = data.idx.flatten()
    data.length = data.B.XD[:, -1:] - data.B.XD[:, :1]
    data.vmp_tensor = torch.as_tensor(data.vmp, device=device)
    data.reference = targets(data)
    return data


@torch.no_grad()
def targets(data):
    B, d, k = data.B, data.d, data.k
    m, _, _ = v6.cell(data, d)
    pot = B.POT[d, k]
    phi, fn, fp = pot.unbind(-1)
    h = B.XD[d].diff()
    dphi, dn, dp = phi.diff(), fn.diff(), fp.diff()
    mid = (phi[:, 1:] + phi[:, :-1]) / 2
    fn_mid = fn[:, :-1] + torch.log1p(torch.sigmoid(dphi / 2) * torch.expm1(dn))
    fp_mid = fp[:, :-1] - torch.log1p(torch.sigmoid(-dphi / 2) * torch.expm1(-dp))
    offset = m.Chi + phi
    psi_n = offset + torch.log(m.Nc)
    psi_p = offset + m.Eg - torch.log(m.Nv)
    jn = m.mn * dd._bernoulli_q(psi_n[:, :-1], psi_n[:, 1:], 1) * (
        torch.exp(fn[:, :-1]) * torch.expm1(dn)) / h
    jp = m.mp * dd._bernoulli_q(psi_p[:, :-1], psi_p[:, 1:], -1) * (
        torch.exp(-fp[:, :-1]) * torch.expm1(-dp)) / h
    sg = torch.stack((jn, jp), -1)
    stored = torch.stack((B.JN[d, k], B.JP[d, k]), -1)
    sg_relative = ((sg - stored).abs().amax((1, 2)) / data.jgen[d]).max().item()
    if not np.isfinite(sg_relative) or sg_relative > 5e-5:
        raise ValueError(f"Las corrientes SG reconstruidas difieren de ∂PV: {sg_relative}")
    dpot = torch.stack((dphi / h, jn / (m.mn * dd.n_density(m, mid, fn_mid)),
                       jp / (m.mp * dd.p_density(m, mid, fp_mid))), -1)
    face_dx = (h[:, :-1] + h[:, 1:]) / 2
    dj = sg.diff(dim=1) / face_dx[..., None]
    # Mantiene la máscara histórica de aristas del mismo lado de la unión.
    good_faces = v20.same_side_edges(B.S[d], data.sj[d])
    good_inner = good_faces[:, :-1] & good_faces[:, 1:]
    return SimpleNamespace(pot=pot, j=stored, dpot=dpot, dj=dj,
                           good_faces=good_faces, good_inner=good_inner,
                           sg_relative=sg_relative)


def raw(model, data, d, vin, s):
    return v18.raw_grid(model, s, data.x[d], vin)


def context(model, data, st, d, k):
    B = data.B
    v = B.V[d, k]
    vin = (v * v3.VTH / st.v_max).float()
    s = B.S[d]
    q = raw(model, data, d, vin, s)[..., :3]
    phi0, phiL, vv = B.PHI0[d, None], B.PHIL[d, None], v[:, None]
    zero = torch.zeros_like(vv)
    initial = v5.decode(q, s, phi0, phiL, vv, zero, zero, st)
    T0 = v6.t_phys(data, d, initial)
    jg = data.jgen[d]
    cn, cp = v5.robin5(data, d, T0 * jg, T0 * jg, v)
    cn, cp = cn[:, None], cp[:, None]
    pot = v5.decode(q, s, phi0, phiL, vv, cn, cp, st)
    T = v6.t_phys(data, d, pot)
    m, _, _ = v6.cell(data, d)
    return SimpleNamespace(phi0=phi0, phiL=phiL, v=vv, vin=vin, cn=cn, cp=cp, pot=pot,
                           T=T[:, None], jg=jg[:, None], m=m, length=data.length[d])


def evaluate_at(model, data, st, d, s, ctx):
    qn = raw(model, data, d, ctx.vin, s)
    pot = v5.decode(qn[..., :3], s, ctx.phi0, ctx.phiL, ctx.v, ctx.cn, ctx.cp, st)
    first, last = v6.v4.F0, v6.v4.FL
    jn = (last - s) / (last - first) * ctx.T + (s - first) * (last - s) * qn[..., 3].double()
    return pot, (jn * ctx.jg, (ctx.T - jn) * ctx.jg)


def channels(model, data, st, d, s, ctx, arm, training, physical=False):
    pot, decoded = evaluate_at(model, data, st, d, s, ctx)

    def derivative(y, graph):
        return torch.autograd.grad(y.sum(), s, create_graph=graph, retain_graph=True)[0] / ctx.length

    slopes = tuple(derivative(field, training or i == 0 or arm == "derivadas")
                   for i, field in enumerate(pot))
    n = dd.n_density(ctx.m, pot[0], pot[1])
    p = dd.p_density(ctx.m, pot[0], pot[2])
    dd_current = (ctx.m.mn * n * slopes[1], ctx.m.mp * p * slopes[2])
    if arm == "derivadas":
        j = dd_current
        j_slopes = tuple(derivative(field, training) for field in j)
    else:
        j = decoded
        jn_slope = derivative(j[0], training)
        j_slopes = (jn_slope, -jn_slope)
    phi_second = None
    if not training or physical:
        phi_second = derivative(slopes[0], training)
    return pot, slopes, j, j_slopes, dd_current, n, p, phi_second


def selected(values, idx):
    return values.gather(1, idx[..., None].expand(*idx.shape, values.shape[-1]))


def measurements(model, data, st, rows, nodes, faces, arm, training, physical=False):
    d, k = data.d[rows], data.k[rows]
    node_s = data.B.S[d].gather(1, nodes)
    face_s = data.sf[d].gather(1, faces)
    s = torch.cat((node_s, face_s), dim=1).detach().requires_grad_()
    ctx = context(model, data, st, d, k)
    pot, slopes, j, dj, dd_current, n, p, phi_second = channels(
        model, data, st, d, s, ctx, arm, training, physical)
    count = nodes.shape[1]
    ref = data.reference
    mask_f = ref.good_faces[rows].gather(1, faces)
    mask_n = ref.good_inner[rows].gather(1, nodes - 1)
    labels_pot = ref.pot[rows]
    labels_dpot = selected(ref.dpot[rows], faces)
    labels_j = selected(ref.j[rows], faces)
    labels_dj = selected(ref.dj[rows], nodes - 1)
    errors = {}
    for i, key in enumerate(FIELDS[:3]):
        errors[key] = (ctx.pot[i] - labels_pot[..., i]).square()
        deriv_error = (slopes[i][:, count:] - labels_dpot[..., i]).square()
        errors[f"d_{key}"] = deriv_error[mask_f]
    for i, key in enumerate(FIELDS[3:]):
        errors[key] = (j[i][:, count:] - labels_j[..., i]).square()
        deriv_error = (dj[i][:, :count] - labels_dj[..., i]).square()
        errors[f"d_{key}"] = deriv_error[mask_n]
    if training and not physical:
        return errors

    B = data.B
    # Evaluate the same three differential residuals at the same interior points.
    G = B.G[d].gather(1, nodes)
    doping = B.ND[d].gather(1, nodes)
    R = dd.recombination(ctx.m, n[:, :count], p[:, :count])
    residual = {
        "poisson": -ctx.m.eps * phi_second[:, :count] - (p[:, :count] - n[:, :count] + doping),
        "continuidad_n": dj[0][:, :count] + G - R,
        "continuidad_p": dj[1][:, :count] - G + R,
    }
    if arm == "decodificador":
        residual.update({f"transporte_{name}": (a - b)[:, :count]
                         for name, a, b in zip(("n", "p"), j, dd_current)})
    valid = (node_s - data.sj[d, None]).abs() > 1e-7
    residual = {key: r[valid] for key, r in residual.items()}
    return errors, residual, {} if training else boundary(model, data, st, d, ctx, arm)


def boundary(model, data, st, d, ctx, arm):
    # VMP22 checks current at the first/last face and potential at the endpoints.
    B = data.B
    s = torch.cat((B.S[d, :1], B.S[d, -1:], data.sf[d, :1], data.sf[d, -1:]), 1)
    s = s.detach().requires_grad_()
    pot, j = evaluate_at(model, data, st, d, s, ctx)
    n = dd.n_density(ctx.m, pot[0][:, :1], pot[1][:, :1])
    p = dd.p_density(ctx.m, pot[0][:, 1:2], pot[2][:, 1:2])
    neq = dd.n_density(ctx.m, ctx.phi0, torch.zeros_like(ctx.v))
    peq = dd.p_density(ctx.m, ctx.phiL, torch.zeros_like(ctx.v))
    if arm == "derivadas":
        # The constitutive view is continuous up to the actual contacts.
        dn = torch.autograd.grad(pot[1].sum(), s, retain_graph=True)[0] / ctx.length
        dp = torch.autograd.grad(pot[2].sum(), s, retain_graph=True)[0] / ctx.length
        je = ctx.m.mn * dd.n_density(ctx.m, pot[0][:, :2], pot[1][:, :2]) * dn[:, :2]
        jh = ctx.m.mp * dd.p_density(ctx.m, pot[0][:, :2], pot[2][:, :2]) * dp[:, :2]
    else:
        je, jh = (value[:, 2:] for value in j)
    vals = (pot[0][:, :1] - ctx.phi0, pot[0][:, 1:2] - ctx.phiL - ctx.v,
            je[:, 1:2], jh[:, :1], je[:, :1] - B.Snl * (n - neq),
            jh[:, 1:2] - B.Spr * (p - peq))
    return dict(zip(CONTACTS, vals))


def spatial_indices(device):
    return torch.arange(1, v18.N - 1, device=device), torch.arange(v18.N - 1, device=device)


def assess(model, data, st, arm):
    model.eval()
    # Only spatial derivatives require autograd here.
    model.requires_grad_(False)
    device = data.x.device
    totals, counts, maxima = {}, {}, {}
    nn, ff = spatial_indices(device)
    for rows in torch.arange(len(data.d), device=device).split(MICRO_STATES):
        errors, residual, contact = measurements(model, data, st, rows,
            nn.expand(len(rows), -1), ff.expand(len(rows), -1), arm, False)
        for key, x in {**errors, **{k: r.square() for k, r in residual.items()}}.items():
            totals[key] = totals.get(key, 0) + float(x.detach().sum())
            counts[key] = counts.get(key, 0) + x.numel()
        for key, x in contact.items():
            maxima[key] = max(maxima.get(key, 0), float(x.detach().abs().max()))
    model.requires_grad_(True)
    errors = {k: totals[k] / counts[k] for k in totals}
    if not all(np.isfinite(list(errors.values()) + list(maxima.values()))):
        raise FloatingPointError("Validación no finita")
    rk = COMMON if arm == "derivadas" else COMMON + ("transporte_n", "transporte_p")
    with torch.no_grad():
        vmp_ref = ((data.vmp_tensor - st.vmp_mean) / st.vmp_std).float()
        errors["vmp"] = float((model.voc(data.x).reshape(-1) - vmp_ref).square().mean())
    return dict(data_mse={k: v for k, v in errors.items() if k not in rk},
                residual_mse={k: errors[k] for k in rk}, contact_max=maxima)


def train_batch(model, data, st, ids, arm, physics, denominators):
    """Fixed weights (operator, 2026-11-28): loss = 10 * L_D + sum_k mean log1p((r_k / (100 tau_k))**2).

    The physics term takes the VMP22 log1p(q**2) form; tau_k is the max train RMSE of the
    SG audit. Vmp is not supervised: PCE and Vmp are inferred from the predicted J-V curve.
    """
    rows = (ids[:, None] * data.idx.shape[1] +
            torch.arange(data.idx.shape[1], device=ids.device)).flatten()
    nn, ff = spatial_indices(ids.device)
    counts = dict(nodes=len(rows) * v18.N, faces=len(rows) * ff.numel(),
                  faces_derivative=data.reference.good_faces[rows].sum(),
                  nodes_derivative=data.reference.good_inner[rows].sum())
    weights = {}
    for field in FIELDS:
        potential = field in FIELDS[:3]
        weights[field] = int(counts["nodes" if potential else "faces"])
        weights[f"d_{field}"] = int(counts["faces_derivative" if potential else "nodes_derivative"])
    totals = {}
    physical_count = ((data.B.S[data.d[rows], 1:-1] -
                       data.sj[data.d[rows], None]).abs() > 1e-7).sum()
    for part in rows.split(MICRO_STATES):
        result = measurements(model, data, st, part,
                              nn.expand(len(part), -1), ff.expand(len(part), -1),
                              arm, True, physical=physics)
        errors, residuals = (result[0], result[1]) if physics else (result, {})
        terms = {}
        for field in FIELDS:
            terms[field] = errors[field].sum() / weights[field]
            terms[f"d_{field}"] = errors[f"d_{field}"].sum() / weights[f"d_{field}"]
        for key, value in residuals.items():
            terms[f"physics_{key}"] = torch.log1p((value / denominators[key]).square()).sum() / physical_count
            weights[f"physics_{key}"] = int(physical_count)
        loss = 10 * sum(v for k, v in terms.items() if not k.startswith("physics_")) + \
            sum(v for k, v in terms.items() if k.startswith("physics_"))
        if not bool(loss.isfinite()):
            raise FloatingPointError("Pérdida de entrenamiento no finita")
        loss.backward()
        for key, value in terms.items():
            totals[key] = totals.get(key, 0) + float(value.detach())
    return totals, weights


def preflight(model, data, st):
    d, k = data.d[:3], data.k[:3]
    with torch.no_grad():
        ctx = context(model, data, st, d, k)
        p, _ = evaluate_at(model, data, st, d, data.B.S[d], ctx)
        _, j = evaluate_at(model, data, st, d, data.sf[d], ctx)
        original = v6.state6(model, data, d, data.B.V[d, k], st)
        for actual, expected in zip((*p, *j), (*original[0], *original[1:3])):
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(ctx.T[:, 0], original[3], atol=1e-12, rtol=1e-10)
    print("PREFLIGHT VMP22: las cinco salidas coinciden con state6", flush=True)


def log_json(path, record):
    with path.open("a") as out:
        out.write(json.dumps(record, allow_nan=False) + "\n")


def read_residual_reference(arm):
    continuous = arm == "derivadas"
    filename = "resultados_continuo3.json" if continuous else "resultados_train.json"
    path = HERE / filename
    if not path.is_file():
        path = HERE.parents[1] / "auditoria-sg" / filename
    audit = json.loads(path.read_text())
    source = audit["particiones"]["train"] if continuous else audit
    if source["dispositivos"] != SPLITS["train"]:
        raise ValueError("El RMSE de referencia debe venir de la partición train completa")
    if continuous:
        maxima = {key: source[key]["maximo"] for key in COMMON}
    else:
        maxima = {key: source["ecuaciones"][sg]["rmse"]["maximo"] for key, sg in SG_KEYS.items()}
    if not all(math.isfinite(x) and x > 0 for x in maxima.values()):
        raise ValueError("RMSE máximos de referencia inválidos")
    return dict(method="continuo3_spline" if continuous else "sg", train_rmse_max=maxima,
                file=filename, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def residual_report(report, reference):
    rmse = {key: math.sqrt(mse) for key, mse in report["residual_mse"].items()}
    maxima = reference["train_rmse_max"]
    return {**report, "residual_rmse": rmse, "residual_reference": reference["method"],
            "residual_rmse_over_train_max": {key: x / maxima[key] for key, x in rmse.items()}}


def predictive_validation(model, data, st):
    curves = {}
    native = v22.validate(model, data, st, curves=curves)
    mask = data.B.VM.cpu().numpy()
    delta = 1000 * (curves["predicted"] - curves["reference"])
    windows = np.take_along_axis(delta, data.idx.cpu().numpy(), axis=1)
    pce_error = np.asarray([100 * (pred["pce"] - true["pce"])
                            for pred, true in curves["terminal"]])
    if not (np.isfinite(delta[mask]).all() and np.isfinite(pce_error).all()):
        raise FloatingPointError("Curva J–V o PCE no finita en validación")
    native["predictive_rmse"] = {
        "JV_full_mA_cm2": float(np.sqrt(np.mean(delta[mask] ** 2))),
        "JV_MPP_mA_cm2": float(np.sqrt(np.mean(windows ** 2))),
        "PCE_full_pp": float(np.sqrt(np.mean(pce_error ** 2))),
    }
    return native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("decodificador",), default="decodificador")
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--match-initialization", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("se requiere al menos una época")
    for name in ("validate", "validation_scores", "save_checkpoint"):
        if not callable(getattr(v22, name, None)):
            raise RuntimeError(f"Campaña VMP22 incompatible en {v22.__file__}: falta {name}")
    reference = read_residual_reference(args.arm)
    denominators = {key: 100 * value for key, value in reference["train_rmse_max"].items()}
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    root = v10.fixed_root()
    refs, rows = split_refs(root, "train")
    specs = data_m.xi_specs(rows)
    parts = {"train": refs}
    for split in ("val", "test"):
        parts[split], _ = split_refs(root, split)
    manifest = {split: [r.uid for r in devices] for split, devices in parts.items()}
    if {name: len(uids) for name, uids in manifest.items()} != SPLITS:
        raise ValueError("Se requiere la partición completa de VMP22")
    if len({u for ids in manifest.values() for u in ids}) != sum(SPLITS.values()):
        raise ValueError("Dispositivos repetidos entre particiones")
    train = load_data(parts["train"], specs, args.device)
    val = load_data(parts["val"], specs, args.device)
    st = v10.Stats8(train, torch.arange(train.B.D, device=train.x.device))
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if source["epoch"] != 50 or source["step"] != 4900:
        raise ValueError("Se requiere el checkpoint final de cinco salidas de 50 épocas")
    v20.check_stats(st.as_dict(), source["stats"], "train versus checkpoint")
    torch.manual_seed(args.seed)
    model = v20.JointPair(v13.Net13(train.x.shape[1])).to(args.device)
    model.load_state_dict(source["model"], strict=True)
    digest = hashlib.sha256()
    for name, parameter in model.state_dict().items():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    initialization_sha = digest.hexdigest()
    if args.match_initialization is not None:
        first = json.loads(args.match_initialization.read_text())
        if first["initialization_sha256"] != initialization_sha or first["uids"] != manifest:
            raise ValueError("La inicialización o los dispositivos difieren entre brazos")
    print(f"Checkpoint común, semilla de muestreo {args.seed}, SHA-256 {initialization_sha}", flush=True)
    preflight(model, val, st)
    # Vmp head frozen and outside the optimizer: Vmp and PCE are inferred from the
    # predicted J-V curve, never supervised (operator, 2026-11-28).
    head = list(model.voc_net.parameters())
    head_ids = {id(p) for p in head}
    for p in head:
        p.requires_grad_(False)
    profile = [p for p in model.parameters() if id(p) not in head_ids]
    if args.preflight_only:
        ids = torch.arange(1, device=train.x.device)
        terms, _ = train_batch(model, train, st, ids, args.arm, args.physics, denominators)
        if "vmp" in terms or any(p.grad is not None for p in head):
            raise RuntimeError("Vmp no debe entrar en la pérdida")
        if args.physics and not all(terms.get(f"physics_{key}", 0) > 0 for key in SG_KEYS):
            raise RuntimeError("La prueba requiere las cinco pérdidas físicas positivas")
        if not all(p.grad is None or bool(p.grad.isfinite().all()) for p in model.parameters()):
            raise FloatingPointError("Gradiente no finito en preflight")
        with torch.no_grad():
            material_rows = model.baseline.profile[0].weight
            if material_rows.grad is None or not bool(material_rows.grad.abs().sum() > 0):
                raise RuntimeError("La prueba requiere gradiente en la rama electrostática")
        report = residual_report(assess(model, val, st, args.arm), reference)
        print("PREFLIGHT PAREADO PASS " + json.dumps(
            {"physics": args.physics, "terms": terms, "residual_rmse": report["residual_rmse"]},
            allow_nan=False), flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    steps_per_epoch = math.ceil(train.B.D / BATCH)
    steps = args.epochs * steps_per_epoch
    warm_steps = max(1, min(500, steps // 10))
    config = dict(arm=args.arm, steps=steps, epochs=args.epochs,
                  steps_per_epoch=steps_per_epoch, seed=args.seed, physics=args.physics,
                  batch_devices=BATCH, micro_states=MICRO_STATES, spatial_grid="VMP22",
                  validation_every_epochs=1, scheduler="VMP22 warmup and cosine",
                  warm_steps=warm_steps, lr_end_fraction=.02,
                  split_sha=v18.SPLIT_SHA, uids=manifest, initialization="five_output_epoch50",
                  source_path=str(args.source), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  initialization_sha256=initialization_sha,
                  campaign_sha=hashlib.sha256(Path(v22.__file__).read_bytes()).hexdigest(),
                  residual_reference=reference,
                  lr=v20.LR, data_weight=10, physics_weight=1,
                  physics_loss="mean log1p((r_k / (100 tau_k))^2), fixed weights",
                  vmp_supervised=False, vmp_head="frozen, outside optimizer",
                  best_selection="PCE_full_pp inferred from the predicted full J-V curve",
                  physics_denominator=denominators, margin=100, sg_reference_error={
                      "train": train.reference.sg_relative, "val": val.reference.sg_relative})
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    opt = torch.optim.Adam(profile, lr=v20.LR)
    device = args.device
    generator = torch.Generator(device=device).manual_seed(args.seed)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1., (i + 1) / warm_steps) *
        (.02 + .98 * .5 * (1 + math.cos(math.pi * min(i, steps) / steps))))

    def validate(step, epoch, native):
        report = residual_report(assess(model, val, st, args.arm), reference)
        report["residual_rmse_over_margin"] = {
            key: value / denominators[key] for key, value in report["residual_rmse"].items()}
        report["predictive_rmse"] = native["predictive_rmse"]
        log_json(args.out / "validacion.jsonl", {"step": step, "epoch": epoch, **report})
        ratios = " ".join(f"{key}={x:.3e}x" for key, x in
                          report["residual_rmse_over_margin"].items())
        predictive = report["predictive_rmse"]
        print(f"{args.arm} época {epoch}/{args.epochs} paso {step}/{steps} "
              f"| RMSE/(100 × máximo train): {ratios} "
              f"| J–V RMSE {predictive['JV_full_mA_cm2']:.6g} mA/cm² "
              f"| PCE RMSE {predictive['PCE_full_pp']:.6g} pp", flush=True)
        return report

    native_initial = predictive_validation(model, val, st)
    profile_keys = tuple(k for k in native_initial["full"] if "_RMSE_" in k)
    scores_best = {tag: math.inf for tag in ("best", "best_jv", "best_profiles")}
    initial = validate(0, 0, native_initial)
    log_json(args.out / "epocas.jsonl", {"step": 0, "epoch": 0, "validation_vmp22": native_initial,
                                       "validation_continuous": initial})
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(train.B.D, device=device, generator=generator)
        epoch_terms = v22.Totals()
        for ids in order.split(BATCH):
            model.train()
            opt.zero_grad(set_to_none=True)
            terms, counts = train_batch(model, train, st, ids, args.arm, args.physics, denominators)
            for name, mean in terms.items():
                epoch_terms.add(name, mean * counts[name], counts[name])
            norms = {"profile": float(torch.nn.utils.clip_grad_norm_(profile, 1, error_if_nonfinite=True))}
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            step += 1
            log_json(args.out / "entrenamiento.jsonl", {"step": step, "epoch": epoch, "devices": len(ids),
                     "lr": lr, "gradient_norm": norms, "terms": terms,
                     "weighted_objective": sum(v if k.startswith("physics_") else 10*v
                                               for k,v in terms.items())})
        native = predictive_validation(model, val, st)
        continuous = validate(step, epoch, native)
        scores = v22.validation_scores(native, native_initial, profile_keys, st)
        # "best" must not use the Vmp head or the true-Vmp window: PCE inferred from the full curve.
        scores["best"] = native["predictive_rmse"]["PCE_full_pp"]
        checkpoint = {"model": model.state_dict(), "step": step, "epoch": epoch,
                      "stats": vars(st), "validation": native}
        improved = []
        if epoch >= math.ceil(.4 * args.epochs):
            for tag, score in scores.items():
                if score < scores_best[tag]:
                    scores_best[tag] = score
                    v22.save_checkpoint(args.out / f"{tag}.pt", checkpoint)
                    improved.append(tag)
        v22.save_checkpoint(args.out / "last.pt", {**checkpoint, "optimizer": opt.state_dict(),
                            "scheduler": sched.state_dict(), "rng_state": generator.get_state()})
        log_json(args.out / "epocas.jsonl", {"step": step, "epoch": epoch, "validation_vmp22": native,
                                           "train_terms": epoch_terms.means(),
                                           "validation_continuous": continuous,
                                           "selected_checkpoints": improved})
        print(f"{args.arm} | época {epoch}/{args.epochs} | paso {step}/{steps} | "
              f"J–V MPP MAE {scores['best_jv']:.6g} mA/cm²", flush=True)
    del train
    test = load_data(parts["test"], specs, args.device)
    report = residual_report(assess(model, test, st, args.arm), reference)
    native_test = predictive_validation(model, test, st)
    (args.out / "test.json").write_text(json.dumps({"step": steps, "epoch": args.epochs,
                                                  "validation_vmp22": native_test, **report},
                                                  indent=2) + "\n")
    (args.out / "DONE").write_text(f"{args.arm}: {args.epochs} épocas, {steps} pasos\n")


if __name__ == "__main__":
    main()
