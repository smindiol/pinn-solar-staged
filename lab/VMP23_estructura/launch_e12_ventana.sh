#!/usr/bin/env bash
# E12 evaluation by the v20 amendment rule: the 7 saved checkpoints on the MPP window, 374 validation devices.
# usage: launch_e12_ventana.sh <cpu|cuda> <threads> [jobs...]   (default jobs: all 7 checkpoints of arm all)
set -euo pipefail
REPO=${REPO:-$HOME/smindiola/pinn-solar-staged}
cd "$REPO/lab/VMP23_estructura"
export STAGED_SRC=$REPO/src PYTHONPATH=$REPO/src
export VMP_NIGHTLAB=$REPO/lab PILOT_DIR=$REPO/lab/VMP22_fisica_pareada
DEV=$1; TH=$2; shift 2
JOBS=("$@")
[ ${#JOBS[@]} -eq 0 ] && JOBS=(all:ep100 all:ep200 all:ep300 all:ep400 all:last all:best_pce all:best_phys)
[ "$DEV" = cpu ] && export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
nice -n 19 "$HOME/smindiola/.venv/bin/python" -B -u eval_e12_ventana.py --device "$DEV" --threads "$TH" \
  --mem-frac 0.35 --out /media/labdatos/DATOS/TDG/E12_una_continuidad/eval_ventana --jobs "${JOBS[@]}" 2>&1 \
  | grep --line-buffered -vi warn
