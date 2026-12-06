"""E15 measures and verdict (experiments v33, E15): r20 physics against control on seeds 2 and 3.

Pure functions over the arrays `eval_e15` writes and the history.json `train_r19` writes; nothing here touches a
network or a file. It also holds the one training input E15 declares, the five data scales `DATA_SCALES` of the
parameters table, which `train_r19` imports so the trainings and this revision read the same constants. Curves are arrays [D, K]; the stored voltages of device i are the first count[i] entries of its
row, the rest is padding. T is the terminal current over J_gen (T > 0 below Voc, as dPV stores it).

  bands        low (stored voltages 0 <= V <= 0.15 V), window (the nine MPP-window indices) and voc (the two stored
               voltages that bracket the reference crossing: k_ref - 1 and k_ref, k_ref the first index with
               T_ref <= 0; the last two stored voltages when the reference never crosses)
  sign error   a stored voltage where sign(T_pred) != sign(T_ref)
  crossing     on the predicted curve: absent (the reference crosses and T_pred > 0 at every stored voltage),
               premature (the first index with T_pred <= 0 comes before k_ref), multiple (T_pred changes sign more
               than once over the stored voltages)
  stability    per training, for every term of its loss (the five data channels, plus the physics terms with
               gradient when the physics weight is not zero): the epoch mean over the epoch-1 mean; a training is
               stable when every parameter of `last` is finite and no ratio exceeds STABILITY_LIMIT
  criterion    (i) both `all` trainings of the criterion seeds stable; (ii) paired two-sided Wilcoxon over the devices
               on the full-curve |PCE error| averaged over the criterion seeds, p < ALPHA with a negative median of
               all - control, and the seed-averaged window PCE MAE of all at most PCE_RATIO_MAX times control's
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

__provenance__ = {
    "revision": "experiments-protocolo-experimental-de-la-pinn-por-etapas-sobre-dpv-v33.md",
    "sections": ["E15"],
    "experiments": ["E15"],
    "invariants": [
        "low_band_is_zero_to_0_15_volts_on_stored_voltages",
        "window_band_is_the_nine_window_indices",
        "voc_band_brackets_the_reference_crossing",
        "sign_errors_ignore_padding",
        "crossing_premature_absent_multiple",
        "sign_table_counts_curves_per_band",
        "seed_average_is_the_per_device_mean",
        "summary_counts_devices_within_one_percent",
        "data_scales_are_the_declared_constants",
        "stability_ratio_is_over_the_epoch_one_mean_of_the_loss_terms",
        "nonfinite_term_or_parameter_is_unstable",
        "criterion_needs_stability_and_the_paired_pce_test",
        "criterion_pending_until_every_criterion_run_exists",
        "evaluation_holds_every_key_the_verdict_reads",
    ],
}

ARMS = ("all", "control")
CRITERION_SEEDS = (2, 3)
EPOCHS = 500
DEVICES = 374
ALPHA = 0.05
PCE_RATIO_MAX = 1.10
STABILITY_LIMIT = 1000.0
LOW_BAND_V = 0.15
BANDS = ("low", "window", "voc")
CROSSINGS = ("premature", "absent", "multiple")
DATA_CHANNELS = ("phi", "phi_n", "phi_p", "Jn", "Jp")
# The five fixed data scales s_c of Eq. 49, declared in the parameters table of experiments v33, E15.
DATA_SCALES = {"phi": 0.00865213119493999, "phi_n": 0.014670124485981616, "phi_p": 0.009359910209395628,
               "Jn": 0.0016446567037440676, "Jp": 0.0016811414010394349}
RESIDUAL_KEYS = {"p95_poisson": "p95dev_poisson", "p95_continuity": "p95dev_continuidad_n",
                 "p95_transport_n": "p95dev_transporte_n", "p95_transport_p": "p95dev_transporte_p"}
# Every per-device array the verdict reads from an evaluation; eval_e15 refuses to write one that lacks any of them.
REQUIRED_DEVICE_KEYS = ("pred_pce_pp", "true_pce_pp", "pce_w_pred_pp", "pce_w_true_pp",
                        *(f"{s}_{k}" for s in ("pred", "true") for k in ("jsc_mAcm2", "voc_mV", "ff_pct", "vmp_mV")),
                        *RESIDUAL_KEYS.values())
ROW = ("pce_MAE_pp", "pce_rel_mean_pct", "within_1pct", "pce_w_MAE_pp", "jsc_MAE_mAcm2", "voc_MAE_mV", "ff_MAE_pp",
       "vmp_MAE_mV")


# ---------------------------------------------------------------- sign errors by voltage band
def stored(count: np.ndarray, width: int) -> np.ndarray:
    """Boolean [D, K]: True on the stored voltages of each device (the first count[i] entries)."""
    count = np.asarray(count, dtype=int)
    return np.arange(width)[None, :] < count[:, None]


def reference_crossing(t_ref: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Per device, the first stored index with T_ref <= 0, or -1 when the reference never crosses."""
    t_ref = np.asarray(t_ref, dtype=float)
    k = np.full(t_ref.shape[0], -1, dtype=int)
    for i, n in enumerate(np.asarray(count, dtype=int)):
        hit = np.flatnonzero(t_ref[i, :n] <= 0)
        if hit.size:
            k[i] = hit[0]
    return k


def band_masks(volts: np.ndarray, count: np.ndarray, window_idx: np.ndarray, t_ref: np.ndarray) -> dict:
    """The three voltage bands as boolean [D, K] masks, restricted to stored voltages."""
    volts = np.asarray(volts, dtype=float)
    count = np.asarray(count, dtype=int)
    D, K = volts.shape
    valid = stored(count, K)
    low = valid & (np.nan_to_num(volts, nan=np.inf) <= LOW_BAND_V + 1e-6)
    window = np.zeros((D, K), dtype=bool)
    window[np.arange(D)[:, None], np.asarray(window_idx, dtype=int)] = True
    window &= valid
    k_ref = reference_crossing(t_ref, count)
    upper = np.where(k_ref >= 1, k_ref, count - 1)
    cols = np.arange(K)[None, :]
    voc = valid & (cols >= upper[:, None] - 1) & (cols <= upper[:, None])
    return {"low": low, "window": window, "voc": voc}


def sign_errors(t_pred: np.ndarray, t_ref: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Boolean [D, K]: stored voltages where the predicted terminal current has the wrong sign."""
    t_pred = np.nan_to_num(np.asarray(t_pred, dtype=float))
    t_ref = np.nan_to_num(np.asarray(t_ref, dtype=float))
    return stored(count, t_pred.shape[1]) & (np.sign(t_pred) != np.sign(t_ref))


def crossing_class(t_pred: np.ndarray, t_ref: np.ndarray, count: np.ndarray) -> dict:
    """Per device booleans `premature`, `absent` and `multiple` of the predicted zero crossing (module docstring)."""
    t_pred = np.asarray(t_pred, dtype=float)
    k_ref = reference_crossing(t_ref, count)
    out = {c: np.zeros(t_pred.shape[0], dtype=bool) for c in CROSSINGS}
    for i, n in enumerate(np.asarray(count, dtype=int)):
        p = t_pred[i, :n]
        kp = np.flatnonzero(p <= 0)
        if k_ref[i] >= 0:
            out["absent"][i] = kp.size == 0
            out["premature"][i] = kp.size > 0 and kp[0] < k_ref[i]
        s = np.sign(p)
        s = s[s != 0]
        out["multiple"][i] = int((s[1:] != s[:-1]).sum()) > 1
    return out


def measures(t_pred, t_ref, volts, count, window_idx) -> dict:
    """Per-device sign-error measures of one arm and seed, as eval_e15 stores them."""
    errors = sign_errors(t_pred, t_ref, count)
    masks = band_masks(volts, count, window_idx, t_ref)
    out = {"sign_errors_total": errors.sum(axis=1).astype(int)}
    out.update({f"sign_{b}": (errors & masks[b]).sum(axis=1).astype(int) for b in BANDS})
    out.update({f"cross_{c}": v for c, v in crossing_class(t_pred, t_ref, count).items()})
    return out


def sign_table(m: Mapping) -> dict:
    """One arm and seed: the row of E15's sign-error table (curves per band and with any crossing defect)."""
    out = {"curves_with_sign_error": int((np.asarray(m["sign_errors_total"]) > 0).sum()),
           "sign_errors": int(np.asarray(m["sign_errors_total"]).sum())}
    for b in BANDS:
        out[f"curves_{b}"] = int((np.asarray(m[f"sign_{b}"]) > 0).sum())
    anyc = np.zeros(np.asarray(m["sign_errors_total"]).shape, dtype=bool)
    for c in CROSSINGS:
        v = np.asarray(m[f"cross_{c}"], dtype=bool)
        out[f"curves_{c}"] = int(v.sum())
        anyc |= v
    out["curves_crossing_any"] = int(anyc.sum())
    return out


# ---------------------------------------------------------------- PCE and figures of merit
def seed_average(per_seed: Sequence[np.ndarray]) -> np.ndarray:
    """Per-device mean over seeds; every seed must hold the same devices and finite values."""
    stack = np.stack([np.asarray(a, dtype=float) for a in per_seed])
    if not np.isfinite(stack).all():
        raise ValueError("seed_average: non-finite per-device value")
    return stack.mean(axis=0)


def pce_abs_error(dev: Mapping) -> np.ndarray:
    """Per device |PCE_pred - PCE_true| of the full curve, in pp."""
    return np.abs(np.asarray(dev["pred_pce_pp"], dtype=float) - np.asarray(dev["true_pce_pp"], dtype=float))


def window_abs_error(dev: Mapping) -> np.ndarray:
    """Per device |PCE_pred - PCE_true| read on the nine MPP-window voltages, in pp."""
    return np.abs(np.asarray(dev["pce_w_pred_pp"], dtype=float) - np.asarray(dev["pce_w_true_pp"], dtype=float))


def _stored(key):
    return lambda dev: np.asarray(dev[key], dtype=float)


# The protocol's paired-comparison table: each per-device quantity, compared on its seed averages.
PAIRED = {"pce_full_error_pp": pce_abs_error, "pce_window_error_pp": window_abs_error,
          **{name: _stored(key) for name, key in RESIDUAL_KEYS.items()}}


def missing_device_keys(dev: Mapping) -> list:
    """The per-device arrays the verdict reads that an evaluation does not hold."""
    return [k for k in REQUIRED_DEVICE_KEYS if k not in dev]


def summary(dev: Mapping) -> dict:
    """One arm and seed: the row of E15's PCE report table."""
    e = pce_abs_error(dev)
    rel = 100 * e / np.abs(np.asarray(dev["true_pce_pp"], dtype=float))
    out = {"devices": int(len(e)), "pce_MAE_pp": float(e.mean()), "pce_rel_mean_pct": float(rel.mean()),
           "within_1pct": int((rel <= 1).sum()), "pce_w_MAE_pp": float(window_abs_error(dev).mean())}
    for name, key in (("jsc_MAE_mAcm2", "jsc_mAcm2"), ("voc_MAE_mV", "voc_mV"), ("ff_MAE_pp", "ff_pct"),
                      ("vmp_MAE_mV", "vmp_mV")):
        d = np.abs(np.asarray(dev[f"pred_{key}"], dtype=float) - np.asarray(dev[f"true_{key}"], dtype=float))
        out[name] = float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")
        out[f"{name}_undefined"] = int((~np.isfinite(d)).sum())
    return out


def mean_sd(values: Sequence[float]) -> dict:
    """Mean and sample standard deviation over seeds (sd is NaN for a single seed)."""
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"), "seeds": int(v.size)}


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired two-sided Wilcoxon signed-rank test of a against b over the devices; median of a - b."""
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = a - b
    p = 1.0 if np.allclose(diff, 0) else float(wilcoxon(a, b, alternative="two-sided").pvalue)
    return {"median_diff": float(np.median(diff)), "p": p, "lower": int((a < b).sum()), "devices": int(len(a))}


# ---------------------------------------------------------------- training stability
def loss_terms(config: Mapping) -> tuple:
    """The terms of a training's loss, from its history config: the data channels, plus the physics terms with
    gradient when the physics weight is not zero."""
    terms = tuple(DATA_CHANNELS)
    if float(config["physics_weight"]):
        terms += tuple(config["physics_terms_with_gradient"])
    return terms


def stability(history: Mapping, limit: float = STABILITY_LIMIT) -> dict:
    """Per training: the largest epoch mean over its epoch-1 mean among the loss terms, its term and epoch, and the
    number of epochs where some term exceeds `limit` times its epoch-1 mean (a non-finite mean counts as exceeding)."""
    epochs = [e for e in history["epochs"] if "train_terms" in e]
    if not epochs or epochs[0]["epoch"] != 1:
        raise ValueError("stability: the history holds no epoch 1")
    terms = loss_terms(history["config"])
    first = {t: float(epochs[0]["train_terms"][t]) for t in terms}
    for t, v in first.items():
        if not (math.isfinite(v) and v > 0):
            raise ValueError(f"stability: epoch-1 mean of {t} is {v}")
    best = (-math.inf, None, None)
    over = 0
    for e in epochs:
        hit = False
        for t in terms:
            v = float(e["train_terms"][t])
            r = v / first[t] if math.isfinite(v) else math.inf
            if r > best[0]:
                best = (r, t, int(e["epoch"]))
            hit |= r > limit
        over += hit
    return {"max_ratio": best[0], "max_term": best[1], "max_epoch": best[2], "epochs_over_limit": over,
            "epochs": len(epochs), "terms": list(terms), "limit": limit}


def params_finite(state: Mapping) -> bool:
    """True when every floating-point tensor of a state dict is finite."""
    import torch

    return all(bool(torch.isfinite(v).all()) for v in state.values()
               if isinstance(v, torch.Tensor) and v.is_floating_point())


def stable(stab: Mapping, finite: bool) -> bool:
    """A training is stable when `last` is finite and no epoch exceeds the limit."""
    return bool(finite) and stab["epochs_over_limit"] == 0


# ---------------------------------------------------------------- verdict
def criterion(trainings: Mapping, evals: Mapping, seeds: Sequence[int] = CRITERION_SEEDS) -> dict:
    """The E15 criterion. `trainings[(arm, seed)]` = {"stability": ..., "finite": bool}; `evals[(arm, seed)]` = the
    per-device arrays of eval_e15. Pending while a training of the criterion seeds is missing; part (ii) needs the
    four evaluations, and an unstable `all` already makes the criterion not met."""
    missing = [f"{a} seed {s}" for a in ARMS for s in seeds if (a, s) not in trainings]
    if missing:
        return {"status": "pending", "missing_trainings": missing}
    part_i = {s: stable(trainings[("all", s)]["stability"], trainings[("all", s)]["finite"]) for s in seeds}
    stability_ok = all(part_i.values())
    out = {"seeds": list(seeds), "stability_met": stability_ok,
           "stability_by_seed": {str(s): v for s, v in part_i.items()}}
    lacking = [f"{a} seed {s}" for a in ARMS for s in seeds if (a, s) not in evals]
    if lacking:
        out.update(status="not met" if not stability_ok else "pending", missing_evaluations=lacking)
        return out
    avg = {a: {q: seed_average([f(evals[(a, s)]) for s in seeds]) for q, f in PAIRED.items()} for a in ARMS}
    tests = {q: paired(avg["all"][q], avg["control"][q]) for q in PAIRED}
    full = tests["pce_full_error_pp"]
    ratio = float(avg["all"]["pce_window_error_pp"].mean() / avg["control"]["pce_window_error_pp"].mean())
    wilcoxon_ok = full["p"] < ALPHA and full["median_diff"] < 0
    window_ok = ratio <= PCE_RATIO_MAX
    out.update(status="met" if stability_ok and wilcoxon_ok and window_ok else "not met",
               wilcoxon_full_curve_met=wilcoxon_ok, window_ratio=ratio, window_ratio_met=window_ok,
               paired_all_minus_control=tests)
    return out


def _fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    return f"{x}" if isinstance(x, (int, np.integer)) else f"{x:.{nd}g}"


def report(result: Mapping) -> str:
    """The four report tables of E15 and the verdict line, as Markdown."""
    L = [f"# E15 (experiments v33): r20 physics vs control, {result['devices']} validation devices, last", "",
         "| Training | Parameters of last finite | Largest ratio over epoch 1 | Term and epoch | "
         "Epochs above the limit |", "| --- | --- | --- | --- | --- |"]
    for key, t in result["stability"].items():
        s = t["stability"]
        L.append(f"| {key} | {_fmt(t['finite'])} | {_fmt(s['max_ratio'])} | {s['max_term']}, epoch {s['max_epoch']} "
                 f"| {s['epochs_over_limit']} |")
    L += ["", "| Arm and seed | " + " | ".join(ROW) + " |", "| --- " * (len(ROW) + 1) + "|"]
    for key, r in result["per_seed"].items():
        L.append(f"| {key} | " + " | ".join(_fmt(r[m]) for m in ROW) + " |")
    for arm, g in result["seed_mean_sd"].items():
        cells = (" | ".join(f"{_fmt(g[m]['mean'])} ± {_fmt(g[m]['sd'])}" for m in ROW) if g
                 else " | ".join("pending" for _ in ROW))
        L.append(f"| {arm}, mean ± sd, seeds {'-'.join(map(str, result['seeds']))} | {cells} |")
    c = result["criterion"]
    L += ["", "| Paired on the devices | Median all - control | Wilcoxon p |", "| --- | --- | --- |"]
    for q, t in (c.get("paired_all_minus_control") or {}).items():
        L.append(f"| {q} | {_fmt(t['median_diff'])} | {_fmt(t['p'], 2)} |")
    L += ["", "| Arm and seed | Curves with sign error 0-0.15 V | in the window | next to Voc | "
          "Premature, absent or multiple crossing |", "| --- | --- | --- | --- | --- |"]
    for key, t in result["sign"].items():
        L.append(f"| {key} | {t['curves_low']} | {t['curves_window']} | {t['curves_voc']} | "
                 f"{t['curves_crossing_any']} |")
    if c["status"] == "pending" and "missing_trainings" in c:
        verdict = "Criterion pending: missing trainings " + ", ".join(c["missing_trainings"]) + "."
    elif "missing_evaluations" in c:
        verdict = (f"Criterion {c['status']}: stability {'met' if c['stability_met'] else 'not met'}; "
                   "missing evaluations " + ", ".join(c["missing_evaluations"]) + ".")
    else:
        t = c["paired_all_minus_control"]["pce_full_error_pp"]
        verdict = (f"Criterion {c['status']}: stability {'met' if c['stability_met'] else 'not met'}; full-curve "
                   f"Wilcoxon p = {t['p']:.2g}, median all - control = {t['median_diff']:.4g} pp; window PCE MAE "
                   f"ratio all/control = {c['window_ratio']:.3f} (limit {PCE_RATIO_MAX}).")
    return "\n".join(L + ["", verdict]) + "\n"
