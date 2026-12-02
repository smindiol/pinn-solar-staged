#!/usr/bin/env bash
# E13 evaluation by the v20 amendment rule: the 7 saved checkpoints of both arms on the MPP window, 374 validation
# devices. usage: launch_e13_ventana.sh <cpu|cuda> <threads> [jobs...]   (default: 7 checkpoints x 2 arms)
set -euo pipefail
REPO=${REPO:-$HOME/smindiola/pinn-solar-staged}
cd "$REPO/lab/VMP23_estructura"
export STAGED_SRC=$REPO/src PYTHONPATH=$REPO/src
export VMP_NIGHTLAB=$REPO/lab PILOT_DIR=$REPO/lab/VMP22_fisica_pareada
DEV=$1; TH=$2; shift 2
JOBS=("$@")
if [ ${#JOBS[@]} -eq 0 ]; then
  for arm in all control; do
    for ck in ep100 ep200 ep300 ep400 last best_pce best_phys; do JOBS+=("$arm:$ck"); done
  done
fi
[ "$DEV" = cpu ] && export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
nice -n 19 "$HOME/smindiola/.venv/bin/python" -B -u eval_e13_ventana.py --device "$DEV" --threads "$TH" \
  --mem-frac 0.35 --out /media/labdatos/DATOS/TDG/E13_lr_adaptativo/eval_ventana --jobs "${JOBS[@]}" 2>&1 \
  | grep --line-buffered -vi warn
