"""HuggingFace ``Trainer`` callback used to fine-tune Chronos-2 with early stopping on validation-origin MAE.

Same idea as ``train_callbacks.BestWeights`` for the Lightning models, but the stopping criterion is not the
training-style loss: it is the mean MAE of the forecasts over the held-out validation origins (the metric the
reports use), computed by ``score_fn(model)``. Step 0 (the pretrained, zero-shot weights) is scored too, so a
fine-tuning run that never beats zero-shot ends with the zero-shot weights and says so.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from transformers.trainer_callback import TrainerCallback


def _append_csv(path: Path, header: list[str], row: list) -> None:
    """Append one row (header first if the file is new); open and close per call so a crash keeps what was written."""
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        if new:
            f.write(",".join(header) + "\n")
        f.write(",".join("" if v is None else str(v) for v in row) + "\n")


class ValOriginEarlyStopping(TrainerCallback):
    """``log_dir``: if given, ``train_loss.csv`` (every logged step) and ``val_curve.csv`` (every check) are appended
    to as training goes. ``print_every``: print the mean train loss of the last that many logged steps (0 = never)."""

    def __init__(
        self,
        score_fn: Callable[[object], float],
        every: int,
        patience: int,
        name: str = "",
        log_dir: Path | str | None = None,
        print_every: int = 10,
    ) -> None:
        self.score_fn = score_fn
        self.every = max(1, int(every))
        self.patience = int(patience)
        self.name = name
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.print_every = int(print_every)
        self._recent_loss: list[float] = []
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
        if self.log_dir is not None:
            _append_csv(self.log_dir / "val_curve.csv", ["step", "val_mae", "best_val_mae", "best_step"],
                        [step, mae, self.best_mae, self.best_step])
        return improved

    # ------------------------------------------------------------------ Trainer events
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._check(model, 0)
        self.zero_shot_mae = self.curve[0][1]
        self._bad_checks = 0  # step 0 is the baseline, not a failed check

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        step, loss = int(state.global_step), float(logs["loss"])
        self.train_loss.append((step, loss))
        if self.log_dir is not None:
            _append_csv(self.log_dir / "train_loss.csv", ["step", "loss", "grad_norm", "learning_rate"],
                        [step, loss, logs.get("grad_norm"), logs.get("learning_rate")])
        self._recent_loss.append(loss)
        if self.print_every > 0 and len(self._recent_loss) >= self.print_every:
            mean = sum(self._recent_loss) / len(self._recent_loss)
            grad = logs.get("grad_norm")
            extra = f" (grad norm {float(grad):.3g})" if grad is not None else ""
            print(f"[{self.name}] step {step}: train loss {mean:.5f}{extra}", flush=True)
            self._recent_loss.clear()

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
