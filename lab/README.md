# lab/ — the E11 code chain, copied verbatim, and E12

This folder holds the research scripts that experiments E11 and E12 (experiments v22) run on. Until 2026-12-01 they
lived outside this repository, in the paper workspace's `analysis/nightlab/` and on the workstation in
`~/smindiola/nightlab/`. They are copied here **byte for byte** so that everything a reviewer needs is in this
repository; only the results stay outside it, on the data disk (`/media/labdatos/DATOS/TDG/...`).

## Why a verbatim copy

E12 is paired with E11: same random initialisation (seed 1), same batch order, same physics points, same code, a
different loss. That pairing holds only if the code is the code E11 ran with, so the 34 files listed in
`MANIFEST.sha256` are not edited. The directory layout is kept as it was because the scripts find each other through
`sys.path` entries relative to their own location (`HERE`, `HERE.parent / "VMP20"`, ...).

- `MANIFEST.sha256`: SHA-256 of every copied file (25 modules of the import closure of `e11_desde_cero.py`,
  `eval_e11_374.py`, `eval_e11_ventana.py`, `split/make_fixed_split.py`, `H02/features.py`, which
  `UJ/ba/ujnet.py` loads by file path rather than by import, and the five JSON inputs the modules read next to
  their own code). `pilot` resolves to `VMP22_fisica_pareada/pilot.py` (workstation:
  `VMP22_pareado_fisica150/pilot.py`, sha256 `5a44e98a...`).
- `check_ws_identity.sh`: run it on the workstation before any E12 launch; it checks this copy against the manifest
  and the workstation tree E11 ran from against the same manifest.

## E12 files (new, not copies)

| File | Role |
| --- | --- |
| `../src/Staged_PINN_Solar/e12.py` | Loss contract with `__provenance__` E12: Poisson, electron continuity and both transports in the gradient; hole continuity detached and logged |
| `../tests/test_e12.py` | One test per invariant of `e12.py` |
| `VMP23_estructura/e12_una_continuidad.py` | Training script: `e11_desde_cero.py` plus the E12 loss contract (`E12_vs_E11.diff` shows every changed line) |
| `VMP23_estructura/launch_e12.sh` | Workstation launcher (`gpu_launch.sh`, operator authorization) |
| `VMP23_estructura/eval_e12_ventana.py`, `launch_e12_ventana.sh` | v20 amendment evaluation of the 7 saved checkpoints, same evaluator as E11 |
| `../scripts/e12_compare.py` | Checkpoint selection, paired Wilcoxon against E11 all and control, criterion verdict |

## Running order on the workstation

1. `lab/check_ws_identity.sh` — must end with "all files match" twice.
2. `pytest tests/test_e12.py` with the workstation interpreter.
3. `lab/VMP23_estructura/launch_e12.sh` through `~/smindiola/gpu_launch.sh` (about 14 h on the RTX A5000).
4. `lab/VMP23_estructura/launch_e12_ventana.sh cuda 8`.
5. `scripts/e12_compare.py --e12 <E12 eval_ventana> --e11 <E11 eval_ventana> --out Staged-PINN-Solar/Results/E12`.
