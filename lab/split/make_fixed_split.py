"""Make THE fixed train / val / test split of base B (500 nodes), once, for every future model.

Rules (operator, 2026-11-18):
* whole JV curves are the unit: a device is dropped entirely if ANY of its voltages or nodes is unconverged
  under the canonical dPV mask (Staged_PINN_Solar.dpv_discrete.convergence_mask -> dpv_mask.npz);
* the split is stratified jointly by efficiency and input parameters: strata = material x PCE quintile (within
  material) x tercile of the first principal component of the standardised inputs xi (within material);
* device level, 80 / 10 / 10, seed 42 (data.SEED), all 500 nodes kept; filtering fewer points later is a
  per-model choice and never changes membership;
* written once: refuses to overwrite an existing split (the split is frozen; its sha256 is stored).

Outputs in --out (default ~/smindiola/data/base_fixed):
  split_fixed.csv   uid, material, group, split, stratum, eff
  split_fixed.json  rule, seed, counts per split / material / stratum, dropped curves, balance table, sha256
  base_fixed_{train,val,test}.h5   the kept devices' groups copied verbatim from dpvB_<material>.h5,
                                   stored under "<material>/<group>"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

SOURCE = os.environ.get("STAGED_SRC", str(Path.home() / "smindiola" / "pinn-solar-staged" / "src"))
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from Staged_PINN_Solar import data, data_m  # noqa: E402

SEED = data.SEED          # 42
FRACTIONS = (0.8, 0.1, 0.1)
SPLITS = ("train", "val", "test")


def xi_matrix(attrs_list):
    cols = []
    for name, kind in data_m.XI_PARAMS:
        v = np.array([float(a[name]) for a in attrs_list])
        cols.append(np.log10(v) if kind == "log" else v)
    X = np.stack(cols, 1)
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)


def pc1(Z):
    if Z.shape[0] < 3:
        return np.zeros(Z.shape[0])
    u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    return Z @ vt[0]


def quantile_bin(v, k):
    if len(v) < k:
        return np.zeros(len(v), dtype=int)
    edges = np.quantile(v, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, v, side="right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-b", default=os.environ.get("DPV_BASE_B", str(Path.home() / "smindiola/data/base_b")))
    ap.add_argument("--mask", default=str(Path.home() / "smindiola/runs/results/dpv_F/dpv_mask.npz"))
    ap.add_argument("--out", default=str(Path.home() / "smindiola/data/base_fixed"))
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "split_fixed.csv").exists():
        sys.exit(f"refusing: {out / 'split_fixed.csv'} exists (the split is frozen)")
    out.mkdir(parents=True, exist_ok=True)

    base_b = Path(a.base_b)
    rows = data_m.read_split(base_b, origins=None)
    sp = data_m.split_m(base_b, rows)
    refs = [r for s in (sp.train, sp.val, sp.test) for r in s if r.source.is_file()]

    mk = np.load(a.mask, allow_pickle=True)
    mask_of = {}
    for d, u in enumerate(mk["uid"]):
        nv = int(mk["n_V"][d])
        mask_of[str(u)] = bool(mk["node_ok"][d, :nv].all() and mk["voltage_ok"][d, :nv].all())

    kept, dropped, attrs_list = [], [], []
    for r in refs:
        ok = mask_of.get(r.uid)
        with h5py.File(r.source, "r") as f:
            at = dict(f[r.key].attrs)
        eff = float(at["eff"])
        if ok is None:
            dropped.append((r.uid, "not in mask"))
        elif not ok:
            dropped.append((r.uid, "unconverged point in curve"))
        elif not np.isfinite(eff) or eff <= 0:
            dropped.append((r.uid, "non-positive efficiency"))
        else:
            kept.append(r)
            attrs_list.append(at)

    eff = np.array([float(at["eff"]) for at in attrs_list])
    mats = np.array([r.material for r in kept])
    strata = np.empty(len(kept), dtype=object)
    for m in sorted(set(mats)):
        idx = np.nonzero(mats == m)[0]
        qb = quantile_bin(eff[idx], 5)
        Z = xi_matrix([attrs_list[i] for i in idx])
        for q in np.unique(qb):
            sub = idx[qb == q]
            tb = quantile_bin(pc1(Z[qb == q]), 3) if len(sub) >= 30 else np.zeros(len(sub), dtype=int)
            for i, t in zip(sub, tb):
                strata[i] = f"{m}|pce{q}|xi{t}"

    rng = np.random.default_rng(SEED)
    assign = np.empty(len(kept), dtype=object)
    pattern = ["train"] * 8 + ["val", "test"]
    for s in sorted(set(strata)):
        idx = np.nonzero(strata == s)[0]
        idx = idx[rng.permutation(len(idx))]
        off = int(rng.integers(10))
        for k, i in enumerate(idx):
            assign[i] = pattern[(k + off) % 10]

    # balance: standardised mean difference of each input and of eff, val/test vs train
    Zall = np.concatenate([xi_matrix([attrs_list[i] for i in np.nonzero(mats == m)[0]]) for m in sorted(set(mats))])
    order = np.concatenate([np.nonzero(mats == m)[0] for m in sorted(set(mats))])
    Z = np.empty_like(Zall)
    Z[order] = Zall
    feats = {name: Z[:, j] for j, (name, _) in enumerate(data_m.XI_PARAMS)}
    feats["eff"] = (eff - eff.mean()) / eff.std()
    balance = {}
    tr = assign == "train"
    for name, v in feats.items():
        balance[name] = {s: float((v[assign == s].mean() - v[tr].mean()) / max(v[tr].std(), 1e-12))
                         for s in ("val", "test")}

    with open(out / "split_fixed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("uid", "material", "group", "split", "stratum", "eff"))
        for r, s, st, e in zip(kept, assign, strata, eff):
            w.writerow((r.uid, r.material, r.group, s, st, repr(e)))
    sha = hashlib.sha256((out / "split_fixed.csv").read_bytes()).hexdigest()

    # copy the kept curves verbatim, all 500 nodes
    for s in SPLITS:
        with h5py.File(out / f"base_fixed_{s}.h5", "w") as dst:
            dst.attrs["split"] = s
            dst.attrs["split_sha256"] = sha
            for r, sa in zip(kept, assign):
                if sa != s:
                    continue
                with h5py.File(r.source, "r") as src:
                    g = dst.require_group(r.material)
                    src.copy(src[r.key], g, name=r.group)

    # verify: membership and byte-identical potentials
    n_checked = 0
    for s in SPLITS:
        with h5py.File(out / f"base_fixed_{s}.h5", "r") as dst:
            for r, sa in zip(kept, assign):
                if sa != s:
                    continue
                with h5py.File(r.source, "r") as src:
                    assert np.array_equal(src[r.key]["pots"][()], dst[r.uid]["pots"][()]), r.uid
                    assert np.array_equal(src[r.key]["Jn"][()], dst[r.uid]["Jn"][()]), r.uid
                n_checked += 1

    counts = {s: int((assign == s).sum()) for s in SPLITS}
    by_mat = {m: {s: int(((mats == m) & (assign == s)).sum()) for s in SPLITS} for m in sorted(set(mats))}
    meta = {"rule": __doc__.split("Outputs")[0].strip(), "seed": SEED, "fractions": FRACTIONS,
            "source": str(base_b), "mask": a.mask, "n_source": len(refs), "n_kept": len(kept),
            "n_dropped": len(dropped), "dropped": dropped, "counts": counts, "by_material": by_mat,
            "n_strata": len(set(strata)), "balance_smd_vs_train": balance, "verified_devices": n_checked,
            "split_sha256": sha}
    (out / "split_fixed.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("n_source", "n_kept", "n_dropped", "counts", "by_material",
                                           "n_strata", "verified_devices", "split_sha256")}, indent=1))
    worst = max(abs(v) for d in balance.values() for v in d.values())
    print("max |SMD| vs train:", round(worst, 3))
    print("SPLIT DONE", flush=True)


if __name__ == "__main__":
    main()
