# dPV canonical system — fixed guide (read before touching any residual, metric or data check)

Status: verified 2026-11-18 on all 2024 base-B devices. Code: `src/Staged_PINN_Solar/dpv_discrete.py`.
Tests: `tests/test_dpv_discrete.py` (data tests need `DPV_BASE_B`; run on the workstation).
Validation and audit scripts: TDG-v2 `analysis/nightlab/dpv_F/`.

## 1. The system the data solve (deltapv, dimensionless)

Unknowns per device and voltage: the nodal potentials `u = (phi_i, phi_n_i, phi_p_i)`, i = 1..N (N = 500, uniform).
Currents are NOT unknowns: they are Scharfetter–Gummel (SG) fluxes on the N-1 faces, functions of two nodes.

| Block | Definition (deltapv source) | Where |
|---|---|---|
| densities | `n = Nc exp(Chi + phi + phi_n)`, `p = Nv exp(-Chi - Eg - phi - phi_p)`, `ni = sqrt(Nc Nv) exp(-Eg/2)` | physics.py |
| recombination | SRH + radiative + **Auger** `(Cn n + Cp p)(np - ni^2)` | recomb.py |
| SG faces | `Jn = mn_i Q_n(psi_n,i, psi_n,i+1) (e^{phi_n,i+1} - e^{phi_n,i}) / dx_i`, `psi_n = Chi + ln Nc + phi`; Taylor branch for `|dpsi| < 1e-5` | current.py |
| continuity | `ddn_i = -R_i + G_i + (Jn_{i+1/2} - Jn_{i-1/2}) / ave_dx_i`, `ddp_i = R_i - G_i + (Jp_{i+1/2} - Jp_{i-1/2}) / ave_dx_i` | ddiff.py |
| Poisson | `(ave_eps dphi/dx |_{i-1/2} - ave_eps dphi/dx |_{i+1/2}) / ave_dx_i - (p - n + Ndop)_i` | poisson.py |
| contacts | `phi(0) = phi0_ohm`, **`phi(L) = phiL_ohm + V/V_th`**; `Jn(0) = Snl (n0 - neq0)`, `Jn(L) = -Snr (nL - neqL)`, `Jp(0) = -Spl (p0 - peq0)`, `Jp(L) = Spr (pL - peqL)` | bcond.py |
| terminal current | `J = J0 * mean_faces(Jn + Jp)` | current.total_current |

Base-B contacts are the E1 velocities: `Snl = Spr = 1e7 cm/s`, `Snr = Spl = 0` (selective contacts).
Auger (cm^6/s): InP (9e-31, 9e-31), Si (1.1e-30, 3e-31), CdTe and E1gen 0.

## 2. Fixed rules

1. **One implementation.** Densities, recombination, SG currents, continuity, Poisson, contacts and terminal current come from `dpv_discrete`. Never re-derive them in a new module.
2. **Sign conventions are deltapv's.** `phi_n` is +E_Fn (n grows with phi_n); the voltage is **added at x = L**. Textbook forms (`n = ni e^{(psi - phi_n)/V_T}`, V at x = 0) are not used in code.
3. **Auger is always in R** for base B. A residual or Eq. 20 current without Auger is wrong for InP and Si.
4. **Terminal current** = mean over faces of `Jn + Jp` (or a head `J(V)` constant in x). Never read one node.
5. **Physics in the data's discretisation.** A physics loss on dPV data uses `residual_F` / `scaled_residual_F` on dPV's own grid (all N nodes of a device, contiguous). A continuous autograd residual is a diagnostic, not the loss against dPV data.
6. **Unconverged cells are excluded** from data, physics and metric terms, through `convergence_mask` (thresholds in the module: continuity 1e-3 of max G, Poisson 1e-6, current spread 1e-3, contacts 1e-3). The prebuilt mask is `~/smindiola/runs/results/dpv_F/dpv_mask.npz` (uid, node_ok [D, Vmax, 500], voltage_ok [D, Vmax]).
7. **Units.** Everything in deltapv's dimensionless units (`Scales`: L_D, kT/q, C0 = 1e19, mu0 = 1); convert only at the edges (V in volts, J in A/cm^2).
8. **Change control.** Any change to `dpv_discrete` must keep `tests/test_dpv_discrete.py` green on the workstation and be recorded in the audit table below.
9. **Filter before anything else.** Every loader, cache, training run and metric drops the unconverged nodes and voltages of rule 6 first; a result computed on unfiltered dPV data is not reported.
10. **Stratified split.** Any new train / val / test split is stratified jointly by efficiency (PCE bins) and by the input parameters (material and binned xi), at device level, with a fixed seed; report the per-stratum counts. Existing splits are kept only for comparability with earlier runs and are labelled as such.
11. **Nothing is sent without the operator.** No push, Kaggle submission or remote launch is made from this guide's work unless the operator says so in the conversation.

## 3. Audit of earlier experiments (2026-11-18)

| Item | Code | Verdict | Size |
|---|---|---|---|
| Voltage at x = L, sign + | `ansatz.py:66`, `m6c.py:112` | correct | — |
| Robin contact signs and E1 velocities | `residuals.py:106-122`, `data.py:61` | correct | data residual p95 2e-7 |
| Auger in R | `m6c.py:210` yes; **`training.py:303` and `:445` (networks A, M) no** | **error for base B** | ∫Auger/∫G: InP p95 1.5e-4, max 1.3e-2; Si p95 3.8e-4, max 7.5e-2; Auger/R median p95: Si 2.9e-2 |
| Terminal current from one node | `m6c.py:254` (`J = J0 Jgen j_n(0)`) | deviates from deltapv (mean of faces) | on data ≤ 3.6e-8 p95, max 2.7e-3 (Si); on a network the gap is the network's flatness error |
| Continuous autograd residuals | `m6c.py:190-213`, `training.py:298-310` | not the data's discretisation | R0(e): mismatch ≥ 1e-2 in 1.0 % of cells |
| Unconverged dPV cells used | all E-series loaders (no mask existed) | small | base_m6: 4488 of 9.19 M samples (0.049 %), 17 of 36 770 voltages; dropped nodes: Si 0.22 %, InP 0.03 % |

## 4. Evaluating between nodes (continuous points)

The SG flux is exact for constant current and linear potential on a segment, so a continuous network may be
checked on any pair `a < b` inside a device with the same formula (`dx = b - a`), and continuity in integral form
`J(b) - J(a) = ∫_a^b (R - G) dx` with a quadrature. Against dPV *data*, only dPV's own nodes are consistent
(the stored solution carries the O(dx^2) error of its grid); use sub-interval checks as a regulariser or a
diagnostic, never to replace the residual on the data grid.
