#!/usr/bin/env bash
# E15 (experiments v31): evaluate one finished training on the 374 validation devices, or write the verdict.
#
#   eval_e15.sh evaluate <all|control> <seed>     -> $E15_RUNS/eval/<arm>_seed<seed>.npz / .json
#   eval_e15.sh verdict [seed ...]                -> $E15_RUNS/eval/e15_verdict.json / .md (default seeds 2 3)
#
# Same roots as launch_e15.sh (E15_RUNS, EPOCHS); the rehearsal is E15_RUNS=$E15_BASE/ensayo EPOCHS=3 with seed 0.
# Launch only through ~/smindiola/gpu_launch.sh, with the operator's authorization.
set -euo pipefail
CMD=${1:?evaluate|verdict}
shift
E15_BASE=/media/labdatos/DATOS/TDG/E15_fisica_r20
E15_RUNS=${E15_RUNS:-$E15_BASE}
EPOCHS=${EPOCHS:-500}
CODE=$E15_BASE/code
case "$E15_RUNS" in "$E15_BASE"|"$E15_BASE"/ensayo) ;; *) echo "E15_RUNS must be $E15_BASE or its ensayo/" >&2; exit 2;; esac
mkdir -p "$E15_RUNS/logs"
cd "$CODE"
export PYTHONPATH=$CODE/src PYTHONDONTWRITEBYTECODE=1
PY="$HOME/smindiola/.venv/bin/python"
case "$CMD" in
  evaluate)
    ARM=${1:?arm}; SEED=${2:?seed}
    "$PY" -u -m Staged_PINN_Solar.eval_e15 evaluate --run "$E15_RUNS/$ARM/seed_$SEED" --arm "$ARM" --seed "$SEED" \
        --epochs "$EPOCHS" --out "$E15_RUNS/eval" 2>&1 | tee -a "$E15_RUNS/logs/eval_${ARM}_seed_$SEED.log" ;;
  verdict)
    SEEDS=("$@"); [ ${#SEEDS[@]} -gt 0 ] || SEEDS=(2 3)
    "$PY" -u -m Staged_PINN_Solar.eval_e15 verdict --runs "$E15_RUNS" --eval "$E15_RUNS/eval" --out "$E15_RUNS/eval" \
        --epochs "$EPOCHS" --seeds "${SEEDS[@]}" 2>&1 | tee -a "$E15_RUNS/logs/verdict.log" ;;
  *) echo "usage: eval_e15.sh evaluate <arm> <seed> | verdict [seed ...]" >&2; exit 2 ;;
esac
