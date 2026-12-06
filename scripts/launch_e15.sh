#!/usr/bin/env bash
# E15 (experiments v31): train one arm and seed with the r20 physics (train_r19) on the workstation.
#
#   launch_e15.sh <all|control> <seed>
#
# Runs from the code copy deployed under the data partition and writes every output there:
#   $E15_RUNS/<arm>/seed_<seed>/   (history.json, last.pt, best_pce.pt, best_phys.pt, epNNN.pt, DONE)
#   $E15_RUNS/logs/<arm>_seed_<seed>.log
# The data scales are the constants of experiments v31 (e15.DATA_SCALES); nothing is read from another run.
# The seed-0 rehearsal uses this same script: E15_RUNS=$E15_BASE/ensayo EPOCHS=3 launch_e15.sh all 0
# train_r19 creates the run folder itself and refuses an existing one, so this script never creates it.
# Launch only through ~/smindiola/gpu_launch.sh, with the operator's authorization.
set -euo pipefail
ARM=${1:?arm (all|control)}
SEED=${2:?seed}
E15_BASE=/media/labdatos/DATOS/TDG/E15_fisica_r20
E15_RUNS=${E15_RUNS:-$E15_BASE}
EPOCHS=${EPOCHS:-500}
CODE=$E15_BASE/code
case "$E15_RUNS" in "$E15_BASE"|"$E15_BASE"/ensayo) ;; *) echo "E15_RUNS must be $E15_BASE or its ensayo/" >&2; exit 2;; esac
OUT=$E15_RUNS/$ARM/seed_$SEED
LOG=$E15_RUNS/logs/${ARM}_seed_$SEED.log
mkdir -p "$E15_RUNS/logs"
cd "$CODE"
export PYTHONPATH=$CODE/src PYTHONDONTWRITEBYTECODE=1
"$HOME/smindiola/.venv/bin/python" -u -m Staged_PINN_Solar.train_r19 \
    --arm "$ARM" --seed "$SEED" --epochs "$EPOCHS" --lr 1e-4 --validate val195 \
    --experiment E15 --out "$OUT" 2>&1 | tee -a "$LOG"
