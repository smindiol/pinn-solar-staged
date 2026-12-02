#!/usr/bin/env bash
# E13 (experiments v24): adaptive lr rule, arms all (E12 loss) and control, from scratch, seed 1, 500 epochs, in
# parallel. Launch only with the operator's authorization, through ~/smindiola/gpu_launch.sh. The code runs from this
# repository (lab/ + src/); the results land on the data disk, outside the repository.
# Run lab/check_ws_identity.sh first: the copied E11 chain must match the code E11 ran with.
set -euo pipefail
REPO=${REPO:-$HOME/smindiola/pinn-solar-staged}
cd "$REPO/lab/VMP23_estructura"
export STAGED_SRC=$REPO/src PYTHONPATH=$REPO/src
export VMP_NIGHTLAB=$REPO/lab PILOT_DIR=$REPO/lab/VMP22_fisica_pareada
S=/media/labdatos/DATOS/TDG/VMP25_refina_fisica/lr2e-6/history.json
ROOT=/media/labdatos/DATOS/TDG/E13_lr_adaptativo
mkdir -p "$ROOT"
for arm in all control; do
  "$HOME/smindiola/.venv/bin/python" -B -u e13_lr_adaptativo.py --arm $arm --epochs 500 --seed 1 \
    --scales-from $S --out $ROOT/$arm/seed_1 > $ROOT/$arm.log 2>&1 &
done
wait
grep -h "E13 .* DONE" $ROOT/all.log $ROOT/control.log | wc -l | grep -qx 2 || { echo "an E13 arm failed"; exit 1; }
echo "E13 TRAINING DONE"
