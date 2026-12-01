"""Freeze a stratified inner holdout of base_fixed train."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

INNER_SPLIT = Path.home() / "smindiola/data/vmp10_inner/inner_split.json"
COUNTS = {"inner_train": 1371, "inner_val": 195}
TRAIN_FILE = "base_fixed_train.h5"


def fixed_root():
    # Guide rule 10: always the frozen base_fixed split (no environment override).
    return Path.home() / "smindiola/data/base_fixed"


def train_attributes(root):
    import h5py

    with h5py.File(root / TRAIN_FILE, "r") as f:
        return {f"{material}/{group}": dict(f[material][group].attrs)
                for material in f for group in f[material]}


def membership_sha256(members):
    payload = {name: sorted(members[name]) for name in COUNTS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_membership(path, train_uids):
    meta = json.loads(path.read_text())
    members = {name: set(meta[name]) for name in COUNTS}
    if any(len(meta[name]) != n or len(members[name]) != n for name, n in COUNTS.items()):
        raise ValueError(f"{path}: expected {COUNTS} with unique device identifiers")
    tr, va = (members[name] for name in COUNTS)
    if tr & va or (tr | va) != train_uids:
        raise ValueError(f"{path}: expected a disjoint partition of base_fixed train")
    if meta["counts"] != COUNTS or meta["sha256"] != membership_sha256(members):
        raise ValueError(f"{path}: counts or SHA-256 do not match membership")
    return tr, va


def main():
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "split"))
    from make_fixed_split import SEED, data_m, pc1, quantile_bin, xi_matrix

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=fixed_root())
    parser.add_argument("--out", type=Path, default=INNER_SPLIT)
    args = parser.parse_args()
    if args.out.exists():
        parser.exit(1, f"Refusing to overwrite {args.out}\n")

    attrs = train_attributes(args.data)
    uids = np.array(sorted(attrs))
    n_val = COUNTS["inner_val"]
    if len(uids) != sum(COUNTS.values()):
        raise ValueError(f"Expected {sum(COUNTS.values())} base_fixed train devices, found {len(uids)}")
    pce = np.array([float(attrs[uid]["eff"]) for uid in uids])
    materials = np.array([uid.split("/", 1)[0] for uid in uids])

    strata = []
    for material in sorted(set(materials)):
        ids = np.flatnonzero(materials == material)
        quintiles = quantile_bin(pce[ids], 5)
        inputs = xi_matrix([attrs[uids[i]] for i in ids])
        for q in np.unique(quintiles):
            in_quintile = quintiles == q
            sub = ids[in_quintile]
            # Match the fixed splitter's minimum count for PC1 terciles.
            terciles = (quantile_bin(pc1(inputs[in_quintile]), 3)
                        if len(sub) >= 30 else np.zeros(len(sub), dtype=int))
            strata.extend(sub[terciles == t] for t in np.unique(terciles))

    # Largest remainders allocate exactly 195 places. Stratum order breaks ties.
    quotas = np.array([len(ids) * n_val for ids in strata])
    sizes, remainders = np.divmod(quotas, len(uids))
    extra = n_val - sizes.sum()
    sizes[np.argsort(-remainders, kind="stable")[:extra]] += 1
    rng = np.random.default_rng(SEED)
    is_val = np.zeros(len(uids), dtype=bool)
    for ids, size in zip(strata, sizes):
        is_val[rng.permutation(ids)[:size]] = True

    members = {"inner_train": uids[~is_val].tolist(), "inner_val": uids[is_val].tolist()}
    features = {"PCE": pce}
    for name, kind in data_m.XI_PARAMS:
        values = np.array([float(attrs[uid][name]) for uid in uids])
        features[name] = np.log10(values) if kind == "log" else values
    balance = {name: float(abs(values[is_val].mean() - values[~is_val].mean())
                           / max(values[~is_val].std(), 1e-12))
               for name, values in features.items()}

    meta = {**members, "counts": COUNTS, "seed": SEED, "sha256": membership_sha256(members),
            "abs_smd_vs_inner_train": balance}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        json.dump(meta, output, indent=2)
        output.write("\n")
    print(f"{args.out} {COUNTS} sha256={meta['sha256']}")
    for name, value in balance.items():
        print(f"{name:>10} |SMD| {value:.6f}")


if __name__ == "__main__":
    main()
