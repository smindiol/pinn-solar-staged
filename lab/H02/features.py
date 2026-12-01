"""Dimensionless H02 inputs derived solely from device configuration."""

import json

import numpy as np
from scipy.constants import e as Q, epsilon_0, k as K_B

N0 = 1e19
VTH = K_B * 300 / Q
EPS0 = epsilon_0 * 1e-2  # C / (V cm)
GROUP_NAMES = (
    "eg_over_vth", "log_ni2_over_n0_squared", "vbi_over_vth", "eps_r",
    "log_ldn_over_lp", "log_ldp_over_ln", "log_wn_over_ln", "log_wp_over_lp",
    "log_debye_nd_over_ln", "log_debye_na_over_lp", "log_ln_over_lp",
    "log_mun_over_mup", "log_total_thickness_over_debye_n0",
)


def denormalize(xi_hat, specs):
    """Reverse the stored train-derived log10 or linear min-max ranges."""
    physical = {}
    for column, (name, kind, lo, hi) in zip(xi_hat.T, json.loads(specs), strict=True):
        if kind == "log":
            physical[name] = np.exp(np.log(lo) + column * (np.log(hi) - np.log(lo)))
        elif kind == "lin":
            physical[name] = lo + column * (hi - lo)
        else:
            raise ValueError(f"Unknown normalization for {name}: {kind}")
    return physical


def physics_groups(p):
    """Use electron mobility in the p layer and hole mobility in the n layer.

    The configuration stores one mobility per carrier species and a common lifetime.
    Debye lengths use device permittivity, including the length at density N0.
    """
    nd, na, ln, lp = (p[key] for key in ("Nd_n", "Na_p", "L_n", "L_p"))
    eg, nc, nv, eps_r = (p[key] for key in ("Eg", "Nc", "Nv", "eps"))
    mn, mp, tau = (p[key] for key in ("mn", "mp", "tau"))

    eg_vth = eg / VTH
    log_ni2 = np.log(nc / N0) + np.log(nv / N0) - eg_vth
    vbi_vth = np.log(nd / N0) + np.log(na / N0) - log_ni2
    debye_sq_density = EPS0 * eps_r * VTH / Q
    # Wn + Wp = W and Nd Wn = Na Wp.
    width = np.sqrt(2 * debye_sq_density * vbi_vth * (1 / nd + 1 / na))
    wn = width * na / (nd + na)
    wp = width * nd / (nd + na)

    groups = np.column_stack((
        eg_vth, log_ni2, vbi_vth, eps_r,
        np.log(np.sqrt(mn * VTH * tau) / lp),
        np.log(np.sqrt(mp * VTH * tau) / ln),
        np.log(wn / ln), np.log(wp / lp),
        np.log(np.sqrt(debye_sq_density / nd) / ln),
        np.log(np.sqrt(debye_sq_density / na) / lp),
        np.log(ln / lp), np.log(mn / mp),
        np.log((ln + lp) / np.sqrt(debye_sq_density / N0)),
    ))
    if not np.isfinite(groups).all():
        raise ValueError("Non-finite physics group in device configuration")
    return groups
