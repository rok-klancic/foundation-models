"""HuggingFace ``Trainer`` callback used to fine-tune Chronos-2 with early stopping on validation-origin MAE.

Same idea as ``train_callbacks.BestWeights`` for the Lightning models, but the stopping criterion is not the
training-style loss: it is the mean MAE of the forecasts over the held-out validation origins (the metric the
reports use), computed by ``score_fn(model)``. Step 0 (the pretrained, zero-shot weights) is scored too, so a
fine-tuning run that never beats zero-shot ends with the zero-shot weights and says so.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from transformers.trainer_callback import TrainerCallback


class ValOriginEarlyStopping(TrainerCallback):
    def __init__(self, score_fn: Callable[[object], float], every: int, patience: int, name: str = "") -> None:
        self.score_fn = score_fn
        self.every = max(1, int(every))
        self.patience = int(patience)
        self.name = name
        self.best_mae = math.inf
        self.best_step = 0
        self.last_step = 0  # step of the last validation check (where training stopped)
        self.zero_shot_mae: float | None = None
        self.curve: list[tuple[int, float]] = []  # (step, validation MAE), step 0 = zero-shot
        self.train_loss: list[tuple[int, float]] = []
        self._state: dict | None = None
        self._bad_checks = 0

    # ------------------------------------------------------------------ helpers
    def _check(self, model, step: int) -> bool:
        """Score ``model``; return True if it is the best so far (its weights are then remembered)."""
        mae = float(self.score_fn(model))
        self.curve.append((step, mae))
        self.last_step = step
        improved = math.isfinite(mae) and mae < self.best_mae
        if improved:
            self.best_mae, self.best_step, self._bad_checks = mae, step, 0
            self._state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            self._bad_checks += 1
        best = f"{self.best_mae:.4f} @ step {self.best_step}"
        print(f"[{self.name}] step {step}: validation MAE {mae:.4f} (best {best})", flush=True)
        return improved

    # ------------------------------------------------------------------ Trainer events
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._check(model, 0)
        self.zero_shot_mae = self.curve[0][1]
        self._bad_checks = 0  # step 0 is the baseline, not a failed check

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.train_loss.append((int(state.global_step), float(logs["loss"])))

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = int(state.global_step)
        if step % self.every != 0 and step < state.max_steps:
            return
        if step == self.last_step:
            return
        self._check(model, step)
        if self._bad_checks >= self.patience:
            print(f"[{self.name}] no improvement for {self.patience} checks; stopping at step {step}", flush=True)
            control.should_training_stop = True

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if self._state is not None:
            model.load_state_dict(self._state)
