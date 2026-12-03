#!/usr/bin/env bash
# E14 (experiments v27): one new seed of both arms, from scratch, 500 epochs, in parallel on the A5000.
#   all     = E12's script and loss (Eq. 49 of r18): e12_una_continuidad.py --arm all
#   control = E11's script, data only:               e11_desde_cero.py --arm control
# Only --seed changes with respect to E12 and E11 (same epochs, lr schedule and fixed data scales). Seed 1 is reused
# from E12 and E11 and never retrained; seeds 4 and 5 need a new deliberation, so only 2 and 3 are accepted.
# Launch only with the operator's authorization, through ~/smindiola/gpu_launch.sh, with no other run of ours on the
# GPU (at most two at once). Run lab/check_ws_identity.sh first. The results land on the data disk.
# usage: launch_e14.sh SEED   (2 first; 3 after the operator reviews seed 2)
set -euo pipefail
SEED=${1:?usage: launch_e14.sh SEED}
case "$SEED" in
  2|3) ;;
  1) echo "seed 1 is reused (E12 all, E11 control) and is not retrained" >&2; exit 1 ;;
  *) echo "E14 trains seeds 2 and 3 only, got: $SEED" >&2; exit 1 ;;
esac
REPO=${REPO:-$HOME/smindiola/pinn-solar-staged}
cd "$REPO/lab/VMP23_estructura"
export STAGED_SRC=$REPO/src PYTHONPATH=$REPO/src
export VMP_NIGHTLAB=$REPO/lab PILOT_DIR=$REPO/lab/VMP22_fisica_pareada
S=/media/labdatos/DATOS/TDG/VMP25_refina_fisica/lr2e-6/history.json
ROOT=/media/labdatos/DATOS/TDG/E14_curva_completa
PY=$HOME/smindiola/.venv/bin/python
for arm in all control; do
  [ ! -e "$ROOT/$arm/seed_$SEED" ] || { echo "$ROOT/$arm/seed_$SEED exists; refusing to overwrite" >&2; exit 1; }
done
mkdir -p "$ROOT"
"$PY" -B -u e12_una_continuidad.py --arm all --epochs 500 --seed "$SEED" --lr 1e-4 --scales-from "$S" \
  --out "$ROOT/all/seed_$SEED" > "$ROOT/all_seed$SEED.log" 2>&1 &
"$PY" -B -u e11_desde_cero.py --arm control --epochs 500 --seed "$SEED" --lr 1e-4 --scales-from "$S" \
  --out "$ROOT/control/seed_$SEED" > "$ROOT/control_seed$SEED.log" 2>&1 &
wait
grep -q "E12 all DONE" "$ROOT/all_seed$SEED.log" && grep -q "E11 control DONE" "$ROOT/control_seed$SEED.log" \
  || { echo "an E14 arm failed (seed $SEED)"; exit 1; }
echo "E14 SEED $SEED TRAINING DONE"
