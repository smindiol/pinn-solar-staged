"""E14 measurements on the full J-V curve read without the Vmp oracle (experiments v27, E14).

The network is trained only on the nine MPP-window states (E12 loss for `all`, E11 control for `control`); E14 changes
nothing in training. After training, the terminal current T is predicted at every stored voltage of each validation
device (`evaluation.curves`, `evaluation.evaluate_set`) and these pure functions turn the per-voltage arrays into the protocol's
measures. Curves are arrays [D, K]; the stored voltages of device i are the first count[i] entries of its row, the rest
is padding. T is normalised by the generation current (T > 0 below Voc, as dPV stores it) and is the quadrature of
`state_decoder.terminal_current`, T = IG - IR with IG = sum ave_dx G / Jgen and IR = sum ave_dx R / Jgen.

  bands          low (stored voltages 0 <= V <= 0.15 V), window (the nine MPP-window indices) and voc (the two stored
                 voltages that bracket the reference crossing: k_ref - 1 and k_ref, k_ref the first index with
                 T_ref <= 0; the last two stored voltages when the reference never crosses)
  sign error     a stored voltage where sign(T_pred) != sign(T_ref)
  crossing       on the predicted curve:
                 absent     the reference crosses and T_pred > 0 at every stored voltage;
                 premature  the first index with T_pred <= 0 comes before k_ref;
                 multiple   T_pred changes sign more than once over the stored voltages
  R substitution inside a block of voltages the predicted recombination is replaced by dPV's with the same
                 quadrature, T_sub = T_pred + IR_pred - IR_true; outside the block T is unchanged. The protocol
                 records how many sign errors disappear (net count), first for the low band, then for the voc band.
  seed average   per device, the mean over seeds (the protocol's statistical unit is the device)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__provenance__ = {
    "revision": "experiments-protocolo-experimental-de-la-pinn-por-etapas-sobre-dpv-v27.md",
    "sections": ["E14"],
    "experiments": ["E14"],
    "invariants": [
        "low_band_is_zero_to_0_15_volts_on_stored_voltages",
        "window_band_is_the_nine_window_indices",
        "voc_band_brackets_the_reference_crossing",
        "sign_errors_ignore_padding",
        "crossing_premature_absent_multiple",
        "r_substitution_replaces_only_r_inside_the_block",
        "fixed_errors_count_sign_errors_removed",
        "sign_table_counts_curves_and_removed_errors",
        "seed_average_is_the_per_device_mean",
        "summary_counts_devices_within_one_percent",
    ],
}

LOW_BAND_V = 0.15
BANDS = ("low", "window", "voc")
CROSSINGS = ("premature", "absent", "multiple")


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
    """The three voltage bands of E14 as boolean [D, K] masks, restricted to stored voltages."""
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


def band_counts(errors: np.ndarray, masks: dict) -> dict:
    """Per device, the number of sign errors in each band."""
    return {b: (errors & masks[b]).sum(axis=1).astype(int) for b in BANDS}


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


def substitute_r(t_pred: np.ndarray, ir_pred: np.ndarray, ir_true: np.ndarray, block: np.ndarray) -> np.ndarray:
    """T with the predicted recombination replaced by dPV's inside `block`: T_pred + IR_pred - IR_true there."""
    t_pred = np.asarray(t_pred, dtype=float)
    swapped = t_pred + np.asarray(ir_pred, dtype=float) - np.asarray(ir_true, dtype=float)
    return np.where(block, swapped, t_pred)


def fixed_errors(t_pred, t_ref, ir_pred, ir_true, count, block) -> np.ndarray:
    """Per device, the net number of sign errors (over all stored voltages) removed by substituting R in `block`."""
    before = sign_errors(t_pred, t_ref, count).sum(axis=1)
    after = sign_errors(substitute_r(t_pred, ir_pred, ir_true, block), t_ref, count).sum(axis=1)
    return (before - after).astype(int)


def measures(t_pred, t_ref, ig, ir_pred, ir_true, volts, count, window_idx) -> dict:
    """Per-device sign-error measures of one arm and seed, as eval_e14.py stores them."""
    errors = sign_errors(t_pred, t_ref, count)
    masks = band_masks(volts, count, window_idx, t_ref)
    out = {"sign_errors_total": errors.sum(axis=1).astype(int)}
    out.update({f"sign_{b}": v for b, v in band_counts(errors, masks).items()})
    out.update({f"cross_{c}": v for c, v in crossing_class(t_pred, t_ref, count).items()})
    out["fixed_low"] = fixed_errors(t_pred, t_ref, ir_pred, ir_true, count, masks["low"])
    out["fixed_voc"] = fixed_errors(t_pred, t_ref, ir_pred, ir_true, count, masks["voc"])
    valid = stored(count, np.asarray(t_pred).shape[1])
    # quadrature checks: T_pred is IG - IR_pred; dPV's own IG - IR_true against its stored face-mean current
    gap_pred = np.abs(np.asarray(t_pred, dtype=float) - (np.asarray(ig) - np.asarray(ir_pred)))
    gap_ref = np.abs(np.asarray(t_ref, dtype=float) - (np.asarray(ig) - np.asarray(ir_true)))
    out["t_quadrature_gap"] = np.where(valid, gap_pred, 0.0).max(axis=1)
    out["ref_quadrature_gap"] = np.where(valid, gap_ref, 0.0).max(axis=1)
    return out


def sign_table(m: dict) -> dict:
    """One arm and seed: the row of E14's sign-error table, from the per-device measures."""
    bad = np.asarray(m["sign_errors_total"]) > 0
    out = {"curves_with_sign_error": int(bad.sum()), "sign_errors": int(np.asarray(m["sign_errors_total"]).sum())}
    for b in BANDS:
        v = np.asarray(m[f"sign_{b}"])
        out[f"curves_{b}"] = int((v > 0).sum())
        out[f"errors_{b}"] = int(v.sum())
    anyc = np.zeros(bad.shape, dtype=bool)
    for c in CROSSINGS:
        v = np.asarray(m[f"cross_{c}"], dtype=bool)
        out[f"curves_{c}"] = int(v.sum())
        anyc |= v
    out["curves_crossing_any"] = int(anyc.sum())
    out["removed_by_dpv_r_low"] = int(np.asarray(m["fixed_low"])[bad].sum())
    out["removed_by_dpv_r_voc"] = int(np.asarray(m["fixed_voc"])[bad].sum())
    return out


def seed_average(per_seed: Sequence[np.ndarray]) -> np.ndarray:
    """Per-device mean over seeds; every seed must hold the same devices and finite values."""
    stack = np.stack([np.asarray(a, dtype=float) for a in per_seed])
    if not np.isfinite(stack).all():
        raise ValueError("seed_average: non-finite per-device value")
    return stack.mean(axis=0)


def pce_abs_error(dev: dict) -> np.ndarray:
    """Per device |PCE_pred - PCE_true| of the full curve, in pp."""
    return np.abs(np.asarray(dev["pred_pce_pp"], dtype=float) - np.asarray(dev["true_pce_pp"], dtype=float))


def window_abs_error(dev: dict) -> np.ndarray:
    """Per device |PCE_pred - PCE_true| on the MPP window (v20 reader), in pp."""
    return np.abs(np.asarray(dev["pce_w_pred_pp"], dtype=float) - np.asarray(dev["pce_w_true_pp"], dtype=float))


def summary(dev: dict) -> dict:
    """One arm and seed: the row of E14's first report table."""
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
