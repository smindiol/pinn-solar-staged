"""J-V sweep and conversion efficiency: dPV's `spline.calcPmax` and the per-curve summary (Voc, Jsc, Vmp, FF, PCE)
behind the full-curve PCE measures of E14 (experiments v28).

`calcPmax` is reimplemented as in the previous TDG implementation (a piecewise quadratic through (V_j, V_j J_j)
with continuous slope and a = 0 on the first piece); the standard-spectrum power of the denominator is the
per-device stored `P_in_std`.
"""

from __future__ import annotations

import numpy as np


__provenance__ = {
    "revision": "experiments-protocolo-experimental-de-la-pinn-por-etapas-sobre-dpv-v28.md",
    "sections": ["E14"],
    "experiments": ["E14"],
    "invariants": [
        "calcpmax_exact_on_quadratic_power",
        "sweep_is_cut_where_dpv_stops",
        "jv_summary_of_a_known_diode_curve",
        "relative_error_percent",
    ],
}

DEFAULT_P_IN_STD = 899.9167906040965   # W/m^2, dPV's standard spectrum (stored per device as P_in_std)
MAX_STEPS = 100


def qspline(x, y):
    """Piecewise quadratic through (x, y), continuous slope, a = 0 on the first piece (dPV spline)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = x.size
    M = np.zeros((3 * (n - 1), 3 * (n - 1)))
    z = np.zeros(3 * (n - 1))
    M[0, 0] = 1
    z[1] = y[0]
    for i in range(n - 1):
        M[3 * i + 1, 3 * i:3 * i + 3] = [x[i] ** 2, x[i], 1]
        z[3 * i + 1] = y[i]
        M[3 * i + 2, 3 * i:3 * i + 3] = [x[i + 1] ** 2, x[i + 1], 1]
        z[3 * i + 2] = y[i + 1]
    for i in range(n - 2):
        M[3 * i + 3, 3 * i:3 * i + 6] = [2 * x[i + 1], 1, 0, -2 * x[i + 1], -1, 0]
    coef = np.linalg.solve(M, z)
    return coef[::3], coef[1::3], coef[2::3]


def _quad(x, coef):
    a, b, c = coef
    return a * x ** 2 + b * x + c


def calc_pmax(v, j):
    """(P_max, V_max) of dPV's calcPmax for J in A/m^2: largest spline value among piece ends and vertices."""
    v = np.asarray(v, dtype=np.float64)
    p = v * np.asarray(j, dtype=np.float64)
    coef = qspline(v, p)
    a, b, _ = coef
    xl, xu = v[:-1], v[1:]
    xm = np.clip(-b / (2 * np.where(a != 0, a, 1)), xl, xu)
    xall = np.concatenate([xl, xu, xm])
    yall = np.concatenate([_quad(xl, coef), _quad(xu, coef), _quad(xm, coef)])
    k = int(np.argmax(yall))
    return float(yall[k]), float(xall[k])


def sweep_length(j) -> int:
    """Number of voltages dPV keeps: it stops at the first k >= 2 with J_{k-1} J_k <= 0 or J_k < 0."""
    j = np.asarray(j, dtype=np.float64)
    for k in range(2, min(j.size, MAX_STEPS)):
        if j[k - 1] * j[k] <= 0 or j[k] < 0:
            return k + 1
    return min(j.size, MAX_STEPS)


def jv_summary(v, j_acm2, p_in_std: float = DEFAULT_P_IN_STD) -> dict:
    """PCE, Pmax, Vmax, Jsc, Voc and FF of a J-V curve (V, A/cm^2), cut where dPV would stop it (Eq. 14)."""
    j_all = np.asarray(j_acm2, dtype=np.float64)
    if not np.all(np.isfinite(j_all)) or j_all.size < 3:
        return {"pce": float("nan"), "pmax": float("nan"), "vmax": float("nan"), "jsc": float("nan"),
                "voc": float("nan"), "ff": float("nan"), "n_voltages": int(j_all.size)}
    k = sweep_length(j_all)
    v = np.asarray(v, dtype=np.float64)[:k]
    j = j_all[:k]
    pmax, vmax = calc_pmax(v, j * 1e4)
    jsc = j[0] * 1e4
    voc = float("nan")
    if j.size >= 2 and j[-1] * j[-2] <= 0 and j[-2] != j[-1]:
        voc = float(v[-2] + j[-2] * (v[-1] - v[-2]) / (j[-2] - j[-1]))
    ff = pmax / (voc * jsc) if np.isfinite(voc) and jsc > 0 else float("nan")
    return {"pce": pmax / p_in_std, "pmax": pmax, "vmax": vmax, "jsc": jsc, "voc": voc, "ff": ff,
            "n_voltages": int(k)}


def relative_error_percent(pce_pred: float, pce_ref: float) -> float:
    """The metric of the protocol: |eta - eta_ref| / eta_ref in percent (NaN stays NaN)."""
    return 100.0 * abs(pce_pred - pce_ref) / abs(pce_ref)
