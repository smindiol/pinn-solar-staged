"""Compute association rules between epoch-to-epoch improvements."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def rule(residual, error):
    a, b = np.asarray(residual, dtype=float), np.asarray(error, dtype=float)
    valid = np.isfinite(a[:-1]) & np.isfinite(a[1:]) & np.isfinite(b[:-1]) & np.isfinite(b[1:])
    dr, de = -np.diff(a)[valid], -np.diff(b)[valid]
    n = len(dr)
    antecedent = int((dr > 0).sum())
    consequent = int((de > 0).sum())
    both = int(((dr > 0) & (de > 0)).sum())
    confidence = both / antecedent if antecedent else None
    baseline = consequent / n if n else None
    positive = valid & (a[:-1] > 0) & (a[1:] > 0) & (b[:-1] > 0) & (b[1:] > 0)
    r = np.log(a[:-1][positive] / a[1:][positive])
    e = np.log(b[:-1][positive] / b[1:][positive])
    rho = float(spearmanr(r, e).statistic) if len(r) > 2 and np.ptp(r) and np.ptp(e) else None
    return {"n": n, "both_lower": both, "residual_lower": antecedent, "error_lower": consequent,
            "support": both / n if n else None, "confidence": confidence, "baseline_error_lower": baseline,
            "lift": confidence / baseline if confidence is not None and baseline else None,
            "spearman_log_reductions": rho, "n_spearman": len(r)}


def summarize(out):
    out = Path(out)
    epochs = [json.loads(row) for row in (out / "epochs.jsonl").read_text().splitlines()]
    if [row["epoch"] for row in epochs] != list(range(len(epochs))):
        raise ValueError("Epoch records are missing or duplicated")
    regions = {name: [r["validation"][name] for r in epochs] for name in ("full", "mpp", "outside_mpp")}
    regions["train_updates"] = [{**r["train_prediction_and_residuals"],
                                  **{f"objective_{k}": v for k, v in r["train_objective_terms"].items()}}
                                 for r in epochs[1:]]
    results = {}
    for name, records in regions.items():
        if len(records) < 2:
            continue
        residuals = [k for k in records[0] if k.endswith("_MAE") and k.startswith(("scaled_", "raw_"))]
        errors = [k for k in records[0] if ("_RMSE_" in k or "JV_MAE" in k or "error" in k
                                           or k.startswith("objective_"))]
        results[name] = {
            r: {e: rule([x[r] for x in records], [x[e] for x in records]) for e in errors}
            for r in residuals
        }
    destination = out / "associations.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)


if __name__ == "__main__":
    import sys

    summarize(sys.argv[1])
