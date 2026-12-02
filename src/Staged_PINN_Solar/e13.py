"""E13 learning-rate rule: halve the lr when the training loss stops falling significantly (experiments v24, E13).

Replaces the fixed cosine of E11 and E12. Each arm applies the rule to its own mean training loss L_t (epoch t):

  warm-up      the lr rises linearly, step by step, from 1e-6 to 5e-5 over epochs 1-20;
  slope test   from epoch 21, at every epoch with at least 20 epochs since the last lr change (or since the end of
               the warm-up), fit ln L_s = a + b s by least squares on the last 20 epochs; if the one-sided 95 % upper
               bound b_hat + t_{0.95, 18} se(b_hat) is not negative, the lr is halved, with a floor of 2e-6;
  guard        if L_t exceeds 10 times the smallest previous L, the lr is halved in that epoch, with the same floor.
               During the warm-up the guard scales the whole ramp by 0.5 (the current lr and the peak) and counts as a
               change (approved map, 2026-12-01).

There is no final cool-down (operator's decision). Validation never decides the lr. The controller is pure Python: the
training script asks lr_for(step) before every optimiser step and calls end_epoch(epoch, L) after every epoch.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

__provenance__ = {
    "revision": "experiments-protocolo-experimental-de-la-pinn-por-etapas-sobre-dpv-v24.md",
    "sections": ["E13"],
    "experiments": ["E13"],
    "invariants": [
        "slope_and_standard_error_are_ordinary_least_squares",
        "warmup_ramps_linearly_per_step_to_the_peak",
        "significant_decline_keeps_the_lr",
        "flat_loss_halves_the_lr_after_a_full_window",
        "every_change_restarts_the_window",
        "explosion_guard_halves_in_the_same_epoch",
        "guard_during_warmup_scales_the_whole_ramp",
        "lr_never_goes_below_the_floor",
    ],
}

# One-sided 95 % quantile of Student's t with 18 degrees of freedom (scipy.stats.t.ppf(0.95, 18)).
T95_18 = 1.7340636066175354


@dataclass(frozen=True)
class RuleConfig:
    start: float = 1e-6
    peak: float = 5e-5
    warmup_epochs: int = 20
    window: int = 20
    factor: float = 0.5
    floor: float = 2e-6
    explosion: float = 10.0
    t_crit: float = T95_18


def slope_test(epochs: Sequence[float], losses: Sequence[float], t_crit: float = T95_18) -> dict:
    """OLS of ln L on the epoch: slope, its standard error and the one-sided upper bound slope + t_crit * se."""
    n = len(epochs)
    if n != len(losses) or n < 3:
        raise ValueError("slope_test needs at least 3 paired values")
    y = [math.log(v) for v in losses]
    xm, ym = sum(epochs) / n, sum(y) / n
    sxx = sum((x - xm) ** 2 for x in epochs)
    slope = sum((x - xm) * (v - ym) for x, v in zip(epochs, y)) / sxx
    intercept = ym - slope * xm
    ssr = sum((v - intercept - slope * x) ** 2 for x, v in zip(epochs, y))
    se = math.sqrt(ssr / (n - 2) / sxx)
    return {"slope": slope, "se": se, "upper": slope + t_crit * se}


class AdaptiveLR:
    """The E13 rule. lr_for(step) gives the lr of a global optimiser step (0-based); end_epoch closes an epoch."""

    def __init__(self, steps_epoch: int, config: RuleConfig = RuleConfig()):
        if steps_epoch < 1:
            raise ValueError("steps_epoch must be positive")
        self.steps_epoch = steps_epoch
        self.cfg = config
        self.scale = 1.0  # warm-up ramp scale; the guard halves it during the warm-up
        self.current = config.peak  # lr after the warm-up
        self.last_change = config.warmup_epochs
        self.losses: dict[int, float] = {}
        self.decisions: list[dict] = []

    # -- per step ---------------------------------------------------------------------------------------------------
    def lr_for(self, step: int) -> float:
        cfg, warm_steps = self.cfg, self.cfg.warmup_epochs * self.steps_epoch
        if step < warm_steps:
            return self.scale * (cfg.start + (cfg.peak - cfg.start) * (step + 1) / warm_steps)
        return self.current

    # -- per epoch --------------------------------------------------------------------------------------------------
    def _halve(self, epoch: int, reason: str, extra: dict) -> dict | None:
        """Halve the lr (after the warm-up) or the ramp scale (during it). lr_before / lr_after are the post-warm-up lr,
        i.e. the peak while the warm-up runs."""
        cfg = self.cfg
        before = self.current
        phase = "warmup" if epoch <= cfg.warmup_epochs else "constant"
        if phase == "warmup":
            scale = max(self.scale * cfg.factor, cfg.floor / cfg.peak)
            if scale >= self.scale:
                return None
            self.scale = scale
            self.current = scale * cfg.peak
        else:
            new = max(self.current * cfg.factor, cfg.floor)
            if new >= self.current:
                return None
            self.current = new
        self.last_change = max(epoch, cfg.warmup_epochs)
        decision = {"epoch": epoch, "reason": reason, "phase": phase, "lr_before": before, "lr_after": self.current,
                    **extra}
        self.decisions.append(decision)
        return decision

    def end_epoch(self, epoch: int, loss: float) -> dict | None:
        """Record the mean training loss of an epoch and apply the guard, then the slope test. Returns the decision
        (a dict with the reason and both lrs) when the lr changed, else None. The new lr applies from the next step."""
        if epoch in self.losses:
            raise ValueError(f"epoch {epoch} already recorded")
        cfg = self.cfg
        previous = [v for v in self.losses.values() if math.isfinite(v)]
        self.losses[epoch] = float(loss)
        if previous and (not math.isfinite(loss) or loss > cfg.explosion * min(previous)):
            return self._halve(epoch, "explosion", {"loss": float(loss), "previous_min": min(previous)})
        if epoch <= cfg.warmup_epochs or epoch - self.last_change < cfg.window:
            return None
        epochs = list(range(epoch - cfg.window + 1, epoch + 1))
        window = [self.losses.get(e, math.nan) for e in epochs]
        if not all(math.isfinite(v) and v > 0 for v in window):
            return None
        test = slope_test(epochs, window, cfg.t_crit)
        if test["upper"] < 0:
            return None
        return self._halve(epoch, "slope", test)

    # -- checkpoint -------------------------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"steps_epoch": self.steps_epoch, "config": asdict(self.cfg), "scale": self.scale,
                "current": self.current, "last_change": self.last_change,
                "losses": {str(k): v for k, v in self.losses.items()}, "decisions": list(self.decisions)}
