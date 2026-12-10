"""Optuna hyper-parameter search on the validation window.

The search space is declared in the model config, e.g.::

    search_space:
      alpha: {type: float, low: 1.0e-4, high: 100, log: true}
      max_depth: {type: int, low: 2, high: 10}
      booster: {type: categorical, choices: [gbtree, dart]}

Each trial is scored by the mean MAE over stations and horizons on the validation target days (minimised).
Spaces made only of categorical parameters (the foundation models' ``context_length``) are searched exhaustively
(optuna ``GridSampler``, one trial per combination, ``tuning.n_trials`` ignored); other spaces use TPE for
``tuning.n_trials`` trials.

* Models without early stopping (ridge, lightgbm) fit on the training window.
* Models with early stopping (N-HiTS, TFT) fit on train + validation with the validation window held out:
  training stops when the validation error has not improved for a few checks and the best weights are kept, so
  the same window decides the stopping step and scores the trial. The validation error is reported to Optuna
  after every check, so a median pruner can stop hopeless trials early. ``tune`` also returns ``final_steps``,
  the median stopping step of the best trials, which the runner uses to refit on train + validation.
"""

from __future__ import annotations

import copy
import math
import statistics
from typing import Any

import numpy as np
import optuna
import pandas as pd

from foundation_models.evaluation import attach_truth, score
from foundation_models.models.base import BaseForecaster
from foundation_models.splits import Protocol, restrict_to_windows

FAILED = 1e9  # objective value of a diverged / non-finite trial (finite so the sampler can handle it)
N_BEST_FOR_STEPS = 3


def suggest(trial: optuna.Trial, name: str, spec: dict[str, Any]) -> Any:
    kind = spec["type"]
    if kind == "float":
        return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "int":
        return trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"Unknown search space type {kind!r} for parameter {name!r}")


def validation_score(
    model: BaseForecaster, df: pd.DataFrame, protocol: Protocol
) -> float:
    """Mean validation MAE of an already-fitted model (lower is better)."""
    preds = model.predict(df, protocol.val_origins)
    scored = attach_truth(restrict_to_windows(preds, protocol.val_windows), df)
    return float(score(scored, ["mae"])["mae"].mean())


def median_best_step(study: optuna.Study, n_best: int = N_BEST_FOR_STEPS) -> int | None:
    """Median stopping step of the ``n_best`` completed trials with the lowest validation MAE."""
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
            and t.value < FAILED and t.user_attrs.get("best_step")]
    best = sorted(done, key=lambda t: t.value)[:n_best]
    if not best:
        return None
    return int(round(statistics.median(t.user_attrs["best_step"] for t in best)))


def tune(
    model_cls: type[BaseForecaster],
    cfg: dict[str, Any],
    df: pd.DataFrame,
    protocol: Protocol,
    covariates: dict[str, list[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(best_params, info)``: the best ``params`` (merged over the defaults in the model config) and,
    for early-stopping models, ``info = {"final_steps": ..., "source": "tuning_top3_median"}`` (else ``{}``)."""
    space = cfg["model"].get("search_space") or {}
    if not space:
        print("[tuning] model has no search_space; skipping")
        return {}, {}

    early = bool(getattr(model_cls, "early_stopping", False))
    val_len = cfg["split"]["val_len"]

    def objective(trial: optuna.Trial) -> float:
        model_cfg = copy.deepcopy(cfg["model"])
        model_cfg["params"] = {**model_cfg.get("params", {}), **{k: suggest(trial, k, s) for k, s in space.items()}}
        model = model_cls(model_cfg, cfg["horizon_max"], covariates, cfg["seed"])
        if early:
            from foundation_models.models.train_callbacks import OptunaPruning

            pruning = OptunaPruning(trial)
            model.extra_callbacks = [pruning]
            model.fit(protocol.train_val, val_size=val_len)
            if pruning.pruned:
                raise optuna.TrialPruned()
            if not model.best_step:  # no finite validation loss: the trial diverged
                return FAILED
            trial.set_user_attr("best_step", int(model.best_step))
        else:
            model.fit(protocol.train)
        value = validation_score(model, df, protocol)
        return FAILED if not np.isfinite(value) else value

    tcfg = cfg["tuning"]
    n_trials = int(tcfg["n_trials"])
    if all(s["type"] == "categorical" for s in space.values()):
        # a purely categorical space is small: try every combination exactly once instead of sampling
        sampler = optuna.samplers.GridSampler({k: list(s["choices"]) for k, s in space.items()}, seed=cfg["seed"])
        n_trials = math.prod(len(s["choices"]) for s in space.values())
        print(f"[tuning] categorical-only search space: grid search over {n_trials} combinations")
    else:
        sampler = optuna.samplers.TPESampler(seed=cfg["seed"])
    pruner = (
        optuna.pruners.MedianPruner(n_startup_trials=int(tcfg.get("pruner_startup_trials", 5)), n_warmup_steps=int(tcfg.get("pruner_warmup_steps", 100)))
        if early else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials)

    n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    print(f"[tuning] best validation MAE = {study.best_value:.4f}  params = {study.best_params}"
          f"  ({len(study.trials)} trials, {n_pruned} pruned)")
    if not early:
        return study.best_params, {}
    steps = [(round(t.value, 4), t.user_attrs.get("best_step")) for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    final_steps = median_best_step(study)
    print(f"[tuning] (validation MAE, stopping step) of the completed trials: {steps}; "
          f"final refit steps = median of the best {N_BEST_FOR_STEPS} = {final_steps}")
    info = {"final_steps": final_steps, "source": "tuning_top3_median"} if final_steps else {}
    return study.best_params, info
