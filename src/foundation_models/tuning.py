"""Optuna hyper-parameter search on the validation window.

The search space is declared in the model config, e.g.::

    search_space:
      alpha: {type: float, low: 1.0e-4, high: 100, log: true}
      max_depth: {type: int, low: 2, high: 10}
      booster: {type: categorical, choices: [gbtree, dart]}

Each trial fits on the training window, forecasts every validation origin, and is scored by the
mean R2 over stations and horizons on the validation target days.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import optuna
import pandas as pd

from foundation_models.evaluation import attach_truth, score
from foundation_models.models.base import BaseForecaster
from foundation_models.splits import Protocol, restrict_to_windows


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
    """Mean validation R2 of an already-fitted model."""
    preds = model.predict(df, protocol.val_origins)
    scored = attach_truth(restrict_to_windows(preds, protocol.val_windows), df)
    return float(score(scored, ["r2"])["r2"].mean())


def tune(
    model_cls: type[BaseForecaster],
    cfg: dict[str, Any],
    df: pd.DataFrame,
    protocol: Protocol,
    covariates: dict[str, list[str]],
) -> dict[str, Any]:
    """Return the best ``params`` (merged over the defaults in the model config)."""
    space = cfg["model"].get("search_space") or {}
    if not space:
        print("[tuning] model has no search_space; skipping")
        return {}

    def objective(trial: optuna.Trial) -> float:
        model_cfg = copy.deepcopy(cfg["model"])
        model_cfg["params"] = {**model_cfg.get("params", {}), **{k: suggest(trial, k, s) for k, s in space.items()}}
        model = model_cls(model_cfg, cfg["horizon_max"], covariates, cfg["seed"])
        model.fit(protocol.train)
        value = validation_score(model, df, protocol)
        return -1e9 if np.isnan(value) else value

    sampler = optuna.samplers.TPESampler(seed=cfg["seed"])
    study = optuna.create_study(direction="maximize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=cfg["tuning"]["n_trials"])
    print(f"[tuning] best validation R2 = {study.best_value:.4f}  params = {study.best_params}")
    return study.best_params
