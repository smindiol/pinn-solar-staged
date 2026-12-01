#!/usr/bin/env bash
# E12 (experiments v22): E11 physics arm with one continuity term, from scratch, seed 1, 500 epochs.
# Launch only with the operator's authorization, through ~/smindiola/gpu_launch.sh. The code runs from this
# repository (lab/ + src/); the results land on the data disk, outside the repository.
# Run lab/check_ws_identity.sh first: the copied E11 chain must match the code E11 ran with.
set -euo pipefail
REPO=${REPO:-$HOME/smindiola/pinn-solar-staged}
cd "$REPO/lab/VMP23_estructura"
export STAGED_SRC=$REPO/src PYTHONPATH=$REPO/src
export VMP_NIGHTLAB=$REPO/lab PILOT_DIR=$REPO/lab/VMP22_fisica_pareada
S=/media/labdatos/DATOS/TDG/VMP25_refina_fisica/lr2e-6/history.json
OUT=/media/labdatos/DATOS/TDG/E12_una_continuidad/all/seed_1
"$HOME/smindiola/.venv/bin/python" -B -u e12_una_continuidad.py --arm all --epochs 500 --seed 1 --lr 1e-4 \
  --scales-from $S --out $OUT 2>&1 | grep --line-buffered -vi warn
