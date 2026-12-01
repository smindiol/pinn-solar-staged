"""E12: re-evaluation of the saved E12 checkpoints by the v20 amendment rule (MPP window, 374 devices as one set).

Same code as eval_e11_ventana.py; only the runs root changes, so E12 and E11 are measured by identical bytes.
Usage: eval_e12_ventana.py --jobs all:ep100 ... --out <dir> (the final line still reads "EVAL E11 VENTANA DONE",
printed by the shared evaluator).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_e11_ventana as W  # noqa: E402

import json  # noqa: E402

RUNS_E12 = Path("/media/labdatos/DATOS/TDG/E12_una_continuidad")


def check_runs_root(root: Path, arm: str = "all") -> None:
    """Refuse to evaluate unless the runs root holds an E12 run: E11 checkpoints written as E12 would pair E11 with
    itself in e12_compare.py."""
    history = root / arm / "seed_1" / "history.json"
    experiment = json.loads(history.read_text())["config"].get("experiment") if history.exists() else None
    if experiment != "E12":
        raise SystemExit(f"{history}: experiment {experiment!r}, expected 'E12'")


if __name__ == "__main__":
    W.E.RUNS = RUNS_E12
    check_runs_root(W.E.RUNS)  # the shared evaluator reads E.RUNS when it loads each checkpoint (eval_e11_ventana.py)
    W.main()
