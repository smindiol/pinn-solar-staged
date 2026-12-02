"""E13: re-evaluation of the saved E13 checkpoints by the v20 amendment rule (MPP window, 374 devices as one set).

Same code as eval_e11_ventana.py; only the runs root changes, so E13, E12 and E11 are measured by identical bytes.
Usage: eval_e13_ventana.py --jobs all:ep100 ... control:best_phys --out <dir> (the final line still reads
"EVAL E11 VENTANA DONE", printed by the shared evaluator).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_e11_ventana as W  # noqa: E402

RUNS_E13 = Path("/media/labdatos/DATOS/TDG/E13_lr_adaptativo")


def check_runs_root(root: Path, arms=("all", "control")) -> None:
    """Refuse to evaluate unless every arm under the runs root is an E13 run of that arm: E11 or E12 checkpoints
    written as E13 would pair a comparator with itself in e13_compare.py."""
    for arm in arms:
        history = root / arm / "seed_1" / "history.json"
        config = json.loads(history.read_text())["config"] if history.exists() else {}
        if config.get("experiment") != "E13" or config.get("arm") != arm:
            raise SystemExit(f"{history}: experiment {config.get('experiment')!r} arm {config.get('arm')!r}, "
                             f"expected 'E13' {arm!r}")


if __name__ == "__main__":
    W.E.RUNS = RUNS_E13
    check_runs_root(W.E.RUNS)  # the shared evaluator reads E.RUNS when it loads each checkpoint (eval_e11_ventana.py)
    W.main()
