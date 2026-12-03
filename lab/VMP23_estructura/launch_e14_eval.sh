#!/usr/bin/env bash
# E14 (experiments v27): full-curve evaluation of the last checkpoint (epoch 500), 374 validation devices as one set.
# Seed 1 reads E12 all and E11 control (reused); seeds 2 and 3 read E14_curva_completa. Launch only with the
# operator's authorization; on cuda, never beside two runs of ours.
# usage: launch_e14_eval.sh <cpu|cuda> <threads> <arm:seed>...   e.g. launch_e14_eval.sh cuda 8 all:1 control:1
set -euo pipefail
REPO=${REPO:-$HOME/smindiola/pinn-solar-staged}
cd "$REPO/lab/VMP23_estructura"
export STAGED_SRC=$REPO/src PYTHONPATH=$REPO/src
export VMP_NIGHTLAB=$REPO/lab PILOT_DIR=$REPO/lab/VMP22_fisica_pareada
DEV=${1:?usage: launch_e14_eval.sh <cpu|cuda> <threads> <arm:seed>...}
TH=${2:?usage: launch_e14_eval.sh <cpu|cuda> <threads> <arm:seed>...}
shift 2
[ $# -gt 0 ] || { echo "usage: launch_e14_eval.sh <cpu|cuda> <threads> <arm:seed>..." >&2; exit 1; }
if [ "$DEV" = cpu ]; then export CUDA_VISIBLE_DEVICES=""; fi
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
nice -n 19 "$HOME/smindiola/.venv/bin/python" -B -u eval_e14.py --device "$DEV" --threads "$TH" \
  --mem-frac 0.35 --out /media/labdatos/DATOS/TDG/E14_curva_completa/eval --jobs "$@" 2>&1 \
  | grep --line-buffered -vi warn
