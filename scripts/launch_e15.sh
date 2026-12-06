#!/usr/bin/env bash
# E15 (experiments v29): train one arm and seed with the r20 physics (train_r19) on the workstation.
#
#   launch_e15.sh <all|control> <seed>
#
# Runs from the code copy deployed under the data partition and writes every output there:
#   $E15_ROOT/<arm>/seed_<seed>/   (history.json, last.pt, best_pce.pt, best_phys.pt, epNNN.pt, DONE)
#   $E15_ROOT/logs/<arm>_seed_<seed>.log
# train_r19 creates the run folder itself and refuses an existing one, so this script never creates it.
# Launch only through ~/smindiola/gpu_launch.sh, with the operator's authorization.
set -euo pipefail
ARM=${1:?arm (all|control)}
SEED=${2:?seed}
E15_ROOT=${E15_ROOT:-/media/labdatos/DATOS/TDG/E15_fisica_r20}
CODE=${CODE:-$E15_ROOT/code}
SCALES=/media/labdatos/DATOS/TDG/VMP25_refina_fisica/lr2e-6/history.json
OUT=$E15_ROOT/$ARM/seed_$SEED
LOG=$E15_ROOT/logs/${ARM}_seed_$SEED.log
mkdir -p "$E15_ROOT/logs"
cd "$CODE"
export PYTHONPATH=$CODE/src PYTHONDONTWRITEBYTECODE=1
"$HOME/smindiola/.venv/bin/python" -u -m Staged_PINN_Solar.train_r19 \
    --arm "$ARM" --seed "$SEED" --epochs 500 --lr 1e-4 --validate val195 \
    --scales-from "$SCALES" --experiment E15 --out "$OUT" 2>&1 | tee -a "$LOG"
