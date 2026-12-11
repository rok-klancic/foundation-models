"""Boruta feature selection (BorutaShap) shared by every model family.

Boruta runs once per (dataset, covariate set, split, model family) on the **training window only**, with a
LightGBM regressor and SHAP importances (``borutashap-modern``). It fits one direct-forecast target per horizon
and keeps the union of the accepted features, so a feature that matters for any horizon survives. What it selects
among, and how the result is applied, depends on the model family:

* tabular models (Ridge, LightGBM) select among their own engineered features
  (:func:`foundation_models.features.build_features` with the model's ``features`` spec: target differences,
  lags and rolling means of the weather, ...) and keep exactly the accepted columns (``selected_features``);
* neural and foundation models take raw covariates and use no lags, so they select among the raw columns only
  (``RAW_SPEC``): an observed-weather column is kept if it was accepted, and a forecast variable (``fc_<var>``)
  is kept, with all of its ``_h<lead>`` columns, if any column of it was accepted.

The selection is cached on disk, so every model of a family that shares the dataset and the covariate set
reuses a single Boruta run.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from foundation_models.features import DEFAULT_SPEC, build_features, horizon_targets
from foundation_models.models.windows import forecast_variables
from foundation_models.paths import RESULTS_DIR

DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "method": "boruta_shap",
    "importance_measure": "shap",  # shap | gini
    "n_trials": 50,
    "percentile": 100,
    "pvalue": 0.05,
    "max_rows": 20000,  # random subsample of the pooled training rows used for each horizon
    "horizons": None,  # None = 1..horizon_max
    "target_transform": "diff",
    "tentative_fix": True,  # decide tentative features by TentativeRoughFix
    "keep_tentative": False,  # without tentative_fix: keep (True) or drop (False) tentative features
    "estimator": {"n_estimators": 200, "num_leaves": 31},
    "cache": True,
}

#: Feature spec of the selection for models that take raw covariates (N-HiTS, TFT, TimesFM, Chronos-2): the target
#: level, the raw observed / forecast columns and the calendar, with no lags, rolling means or target differences
RAW_SPEC: dict[str, Any] = {"target_diffs": [], "weather_lags": [], "weather_windows": [], "calendar": True}
FALLBACK_FEATURES = ["y_level"]  # kept when Boruta accepts nothing, so a model never gets zero features
_OBS_SUFFIX = re.compile(r"_(?:lag|ma)\d+$")


@dataclass
class FeatureSelection:
    features: list[str]  # accepted engineered columns, in build_features order
    covariates: dict[str, list[str]]  # covariate groups reduced to the raw columns that survive
    per_horizon: dict[int, list[str]] = field(default_factory=dict)  # accepted features of each horizon
    n_candidates: int = 0
    seconds: float = 0.0
    cached: bool = False
    key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": self.features,
            "covariates": self.covariates,
            "per_horizon": {str(h): f for h, f in self.per_horizon.items()},
            "n_candidates": self.n_candidates,
            "n_selected": len(self.features),
            "seconds": round(self.seconds, 2),
            "cached": self.cached,
            "key": self.key,
        }

    def summary(self) -> str:
        groups = ", ".join(f"{g}: {len(c)}" for g, c in self.covariates.items()) or "none"
        return (f"{len(self.features)}/{self.n_candidates} engineered features accepted; "
                f"raw covariates kept -> {groups}{' (cached)' if self.cached else ''}")


def feature_selection_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The ``feature_selection`` section of ``cfg`` over the defaults (so partial or missing sections work)."""
    section = cfg.get("feature_selection") or {}
    return {**DEFAULTS, **section, "estimator": {**DEFAULTS["estimator"], **(section.get("estimator") or {})}}


def raw_units(features: list[str], covariates: dict[str, list[str]]) -> dict[str, list[str]]:
    """Engineered feature names -> the raw covariate columns they are built from (empty groups dropped)."""
    chosen = set(features)
    out: dict[str, list[str]] = {}

    obs = covariates.get("weather_obs", [])
    kept_obs = {_OBS_SUFFIX.sub("", f) for f in chosen} | chosen
    out["weather_obs"] = [c for c in obs if c in kept_obs]

    fc = covariates.get("weather_forecast", [])
    variable_of = {c: v for c in fc for v in forecast_variables([c])}  # fc_tn_h3 -> fc_tn
    kept_vars = {variable_of[f] for f in chosen if f in variable_of}
    # keep every lead of a kept variable: the neural / window models index the leads themselves
    out["weather_forecast"] = [c for c in fc if variable_of.get(c) in kept_vars]

    return {g: cols for g, cols in out.items() if cols and g in covariates}


def run_boruta(
    train: pd.DataFrame,
    covariates: dict[str, list[str]],
    spec: dict[str, Any] | None,
    fs: dict[str, Any],
    horizon_max: int,
    seed: int,
) -> FeatureSelection:
    """Run BorutaShap on the training frame (one run per horizon) and return the union of accepted features."""
    from BorutaShap import BorutaShap
    from lightgbm import LGBMRegressor

    start = time.time()
    train = train.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    X_all = build_features(train, covariates, spec)
    targets = horizon_targets(train, horizon_max, fs["target_transform"])
    horizons = list(fs["horizons"] or range(1, horizon_max + 1))
    rng = np.random.default_rng(seed)

    accepted_by_h: dict[int, list[str]] = {}
    for h in horizons:
        y = targets[f"target_h{h}"].to_numpy()
        rows = np.flatnonzero(~np.isnan(y))
        if len(rows) > fs["max_rows"]:
            rows = np.sort(rng.choice(rows, size=int(fs["max_rows"]), replace=False))
        X = X_all.iloc[rows].reset_index(drop=True)
        estimator = LGBMRegressor(
            n_estimators=int(fs["estimator"]["n_estimators"]),
            num_leaves=int(fs["estimator"]["num_leaves"]),
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        boruta = BorutaShap(
            model=estimator,
            importance_measure=fs["importance_measure"],
            classification=False,
            percentile=int(fs["percentile"]),
            pvalue=float(fs["pvalue"]),
        )
        # train_or_test="train": the default "test" would shuffle-split the rows of a time series
        boruta.fit(X=X, y=pd.Series(y[rows]), n_trials=int(fs["n_trials"]), random_state=seed,
                   train_or_test="train", verbose=False)
        accepted = list(boruta.accepted)
        tentative = list(boruta.tentative)
        if tentative and fs["tentative_fix"]:
            with contextlib.redirect_stdout(io.StringIO()):  # it prints every feature it decides on
                boruta.TentativeRoughFix()
            accepted = list(boruta.accepted)
        elif tentative and fs["keep_tentative"]:
            accepted += tentative
        accepted_by_h[h] = [c for c in X_all.columns if c in set(accepted)]
        print(f"[feature selection] h={h}: {len(accepted_by_h[h])}/{X_all.shape[1]} features accepted "
              f"({len(rows)} rows)")

    kept = set().union(*accepted_by_h.values())
    features = [c for c in X_all.columns if c in kept] or [c for c in FALLBACK_FEATURES if c in X_all.columns]
    return FeatureSelection(
        features=features,
        covariates=raw_units(features, covariates),
        per_horizon=accepted_by_h,
        n_candidates=int(X_all.shape[1]),
        seconds=time.time() - start,
    )


def _cache_key(
    dataset: str, train: pd.DataFrame, covariates: dict[str, list[str]], spec: dict[str, Any] | None,
    fs: dict[str, Any], horizon_max: int, seed: int,
) -> str:
    span = train.groupby("unique_id")["ds"].agg(["min", "max", "size"])
    payload = {
        "dataset": dataset,
        "stations": {uid: [str(r["min"]), str(r["max"]), int(r["size"])] for uid, r in span.iterrows()},
        "covariates": covariates,
        "spec": {**DEFAULT_SPEC, **(spec or {})},
        "fs": {k: v for k, v in fs.items() if k not in ("enabled", "cache")},
        "horizon_max": horizon_max,
        "seed": seed,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def select_features(
    dataset: str,
    train: pd.DataFrame,
    covariates: dict[str, list[str]],
    cfg: dict[str, Any],
    cache_root: Path = RESULTS_DIR,
    engineered: bool = True,
) -> FeatureSelection:
    """Boruta selection for ``cfg`` on the training frame, read from / written to the on-disk cache.

    ``engineered=True`` (Ridge, LightGBM) selects among the model's own engineered features (its ``features``
    spec: lags, rolling means, ...). ``engineered=False`` (models that take raw covariates) selects among the
    raw columns only (``RAW_SPEC``). The spec is part of the cache key, so the two kinds never share an entry.
    """
    fs = feature_selection_config(cfg)
    spec = cfg.get("model", {}).get("features") if engineered else RAW_SPEC
    horizon_max, seed = cfg["horizon_max"], cfg["seed"]
    key = _cache_key(dataset, train, covariates, spec, fs, horizon_max, seed)
    path = cache_root / "_cache" / "feature_selection" / f"{key}.json"

    if fs["cache"] and path.exists():
        saved = json.loads(path.read_text())
        features = saved["features"]
        return FeatureSelection(
            features=features,
            covariates=raw_units(features, covariates),
            per_horizon={int(h): f for h, f in saved["per_horizon"].items()},
            n_candidates=saved["n_candidates"],
            seconds=saved["seconds"],
            cached=True,
            key=key,
        )

    sel = run_boruta(train, covariates, spec, fs, horizon_max, seed)
    sel.key = key
    if fs["cache"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sel.to_dict(), indent=2))
    return sel


def model_cfg_with_selection(model_cls: type, model_cfg: dict[str, Any], sel: FeatureSelection) -> dict[str, Any]:
    """Copy of ``model_cfg`` carrying the accepted engineered features, for models that build them."""
    out = copy.deepcopy(model_cfg)
    if getattr(model_cls, "engineered_features", False):
        out["selected_features"] = list(sel.features)
    return out
