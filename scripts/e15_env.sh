# E15 (experiments v32): the roots shared by launch_e15.sh and eval_e15.sh; sourced, never run.
# E15_RUNS is the production root or its rehearsal ensayo/; anything else, and the retired E15_ROOT / CODE
# overrides, stop the script before it starts a process.
E15_BASE=/media/labdatos/DATOS/TDG/E15_fisica_r20
CODE=$E15_BASE/code
if [ -n "${E15_ROOT:-}" ]; then
    echo "E15_ROOT is retired: set E15_RUNS ($E15_BASE or $E15_BASE/ensayo)" >&2; exit 2
fi
E15_RUNS=${E15_RUNS:-$E15_BASE}
EPOCHS=${EPOCHS:-500}
case "$E15_RUNS" in "$E15_BASE"|"$E15_BASE"/ensayo) ;; *) echo "E15_RUNS must be $E15_BASE or $E15_BASE/ensayo" >&2; exit 2;; esac
