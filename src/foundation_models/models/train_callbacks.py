"""Lightning callbacks used when training the neuralforecast models with a validation set.

Neuralforecast logs the validation loss (MAE in the units of the target) as ``ptl/val_loss`` after every
``val_check_steps`` training steps. Its own ``EarlyStopping`` callback only stops training; it does not restore
the best weights (and checkpointing is off), which is what ``BestWeights`` is for.
"""

from __future__ import annotations

import math

import pytorch_lightning as pl

VAL_LOSS = "ptl/val_loss"


def _val_loss(trainer: pl.Trainer) -> float | None:
    value = trainer.callback_metrics.get(VAL_LOSS)
    return None if value is None else float(value)


class BestWeights(pl.Callback):
    """Remember the weights with the lowest validation loss and put them back when training ends."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.best_loss = math.inf
        self.best_step: int | None = None  # global step of the best validation check
        self.last_step = 0  # global step of the last validation check (where training stopped)
        self.state: dict | None = None

    def __deepcopy__(self, memo):  # NeuralForecast deep-copies its models; keep one shared instance to read results from
        return self

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.reset()

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        loss = _val_loss(trainer)
        if loss is None:
            return
        self.last_step = int(trainer.global_step)
        if loss < self.best_loss:
            self.best_loss, self.best_step = loss, int(trainer.global_step)
            self.state = {k: v.detach().cpu().clone() for k, v in pl_module.state_dict().items()}

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self.state is not None:
            pl_module.load_state_dict(self.state)


class OptunaPruning(pl.Callback):
    """Report the validation loss to an Optuna trial and stop training if the pruner says so."""

    def __init__(self, trial) -> None:
        self.trial = trial
        self.pruned = False

    def __deepcopy__(self, memo):  # NeuralForecast deep-copies its models; keep one shared instance to read results from
        return self

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        loss = _val_loss(trainer)
        if loss is None or math.isnan(loss):
            return
        self.trial.report(loss, int(trainer.global_step))
        if self.trial.should_prune():
            self.pruned = True
            trainer.should_stop = True
