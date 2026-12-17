"""Feature selection shared by every model family: Boruta (BorutaShap, default) or FASTENER (ridge / lightgbm).

FASTENER (``feature_selection.method: fastener``, vendored in ``third_party/fastener``) is a genetic *wrapper*
search: per horizon it looks for the best subset of every size by fitting the model itself (its own pipeline, ridge or
lightgbm) on the training rows and scoring on a chronological tail of the training window, then keeps the smallest
subset within a tolerance of the best score and unions the horizons. Because the score comes from the model, the
selection is per model (it is not shared between ridge and lightgbm) and only applies to the models that build
engineered features. See :func:`run_fastener`.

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
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from filelock import FileLock, Timeout
from joblib import Parallel, delayed

from foundation_models.features import DEFAULT_SPEC, build_features, horizon_targets
from foundation_models.models.windows import forecast_variables
from foundation_models.parallel import n_jobs as default_jobs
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
    # FASTENER only (method "fastener"); see configs/base.yaml
    "fastener": {
        "number_of_rounds": 100,
        "max_model_fits": 3000,
        "pool_size": 3,
        "mutation_prob": None,  # None = 1 / n_features
        "val_tail_days": 365,
        "metric": "mae",  # score of a subset on the held-out tail: mae | rmse
        "pareto_tolerance": 0.0,
        "search_params": {"lightgbm": {"n_estimators": 100}},
        "keep_logs": False,
    },
}
METHODS = ("boruta_shap", "fastener")
FASTENER_METRICS = ("mae", "rmse")  # error metrics of FASTENER's Evaluator (it negates them, higher score = better)
#: settings that only one method reads; left out of the other method's cache key so they cannot invalidate it
_BORUTA_ONLY = ("importance_measure", "n_trials", "percentile", "pvalue", "tentative_fix", "keep_tentative", "estimator")
_FASTENER_ONLY = ("fastener",)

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
    method: str = "boruta_shap"
    details: dict[str, Any] = field(default_factory=dict)  # method-specific, per horizon (FASTENER: the Pareto front)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "features": self.features,
            "covariates": self.covariates,
            "per_horizon": {str(h): f for h, f in self.per_horizon.items()},
            "n_candidates": self.n_candidates,
            "n_selected": len(self.features),
            "seconds": round(self.seconds, 2),
            "cached": self.cached,
            "key": self.key,
            "details": self.details,
        }

    def summary(self) -> str:
        groups = ", ".join(f"{g}: {len(c)}" for g, c in self.covariates.items()) or "none"
        return (f"{len(self.features)}/{self.n_candidates} engineered features accepted; "
                f"raw covariates kept -> {groups}{' (cached)' if self.cached else ''}")


def feature_selection_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The ``feature_selection`` section of ``cfg`` over the defaults (so partial or missing sections work)."""
    section = cfg.get("feature_selection") or {}
    fs = {
        **DEFAULTS, **section,
        "estimator": {**DEFAULTS["estimator"], **(section.get("estimator") or {})},
        "fastener": {**DEFAULTS["fastener"], **(section.get("fastener") or {})},
    }
    if fs["method"] not in METHODS:
        raise ValueError(f"feature_selection.method must be one of {METHODS}, not {fs['method']!r}")
    if fs["fastener"]["metric"] not in FASTENER_METRICS:
        raise ValueError(
            f"feature_selection.fastener.metric must be one of {FASTENER_METRICS}, not {fs['fastener']['metric']!r}"
        )
    return fs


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


def _boruta_one(X: pd.DataFrame, y: np.ndarray, fs: dict[str, Any], seed: int) -> list[str]:
    """BorutaShap on one horizon's rows; returns the accepted columns. Module-level and self-contained (BorutaShap
    reseeds the global numpy RNG in ``fit``), so it gives the same answer in any worker process."""
    from BorutaShap import BorutaShap
    from lightgbm import LGBMRegressor

    estimator = LGBMRegressor(
        n_estimators=int(fs["estimator"]["n_estimators"]),
        num_leaves=int(fs["estimator"]["num_leaves"]),
        random_state=seed,
        n_jobs=1,  # horizons run side by side instead; one thread each keeps the result machine-independent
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
    boruta.fit(X=X, y=pd.Series(y), n_trials=int(fs["n_trials"]), random_state=seed,
               train_or_test="train", verbose=False)
    accepted = list(boruta.accepted)
    tentative = list(boruta.tentative)
    if tentative and fs["tentative_fix"]:
        with contextlib.redirect_stdout(io.StringIO()):  # it prints every feature it decides on
            boruta.TentativeRoughFix()
        accepted = list(boruta.accepted)
    elif tentative and fs["keep_tentative"]:
        accepted += tentative
    return accepted


def run_boruta(
    train: pd.DataFrame,
    covariates: dict[str, list[str]],
    spec: dict[str, Any] | None,
    fs: dict[str, Any],
    horizon_max: int,
    seed: int,
    n_jobs: int | None = None,
) -> FeatureSelection:
    """Run BorutaShap on the training frame (one run per horizon) and return the union of accepted features.

    The horizons are independent and run in ``n_jobs`` worker processes (default ``FM_N_JOBS``), one thread each;
    the row subsamples are drawn here, in horizon order, so the result does not depend on ``n_jobs``."""
    import BorutaShap  # noqa: F401  (fail early, in the parent, if the optional extra is missing)

    start = time.time()
    train = train.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    X_all = build_features(train, covariates, spec)
    targets = horizon_targets(train, horizon_max, fs["target_transform"])
    horizons = list(fs["horizons"] or range(1, horizon_max + 1))
    rng = np.random.default_rng(seed)

    tasks = []
    for h in horizons:
        y = targets[f"target_h{h}"].to_numpy()
        rows = np.flatnonzero(~np.isnan(y))
        if len(rows) > fs["max_rows"]:
            rows = np.sort(rng.choice(rows, size=int(fs["max_rows"]), replace=False))
        tasks.append((X_all.iloc[rows].reset_index(drop=True), y[rows]))

    jobs = max(1, min(len(horizons), default_jobs() if n_jobs is None else n_jobs))
    # processes, not threads: BorutaShap draws from the global numpy RNG, which threads would share
    results = Parallel(n_jobs=jobs, backend="loky", inner_max_num_threads=1)(
        delayed(_boruta_one)(X, y, fs, seed) for X, y in tasks
    )
    accepted_by_h: dict[int, list[str]] = {}
    for h, (X, _), accepted in zip(horizons, tasks, results, strict=True):
        accepted_by_h[h] = [c for c in X_all.columns if c in set(accepted)]
        print(f"[feature selection] h={h}: {len(accepted_by_h[h])}/{X_all.shape[1]} features accepted "
              f"({len(X)} rows)")

    kept = set().union(*accepted_by_h.values())
    features = [c for c in X_all.columns if c in kept] or [c for c in FALLBACK_FEATURES if c in X_all.columns]
    return FeatureSelection(
        features=features,
        covariates=raw_units(features, covariates),
        per_horizon=accepted_by_h,
        n_candidates=int(X_all.shape[1]),
        seconds=time.time() - start,
    )


def pareto_choice(scores: dict[int, float], tolerance: float) -> int:
    """Size of the smallest subset whose score is within ``tolerance`` (relative) of the best one.

    ``scores`` maps subset size -> score of the best subset of that size on FASTENER's Pareto front, higher is
    better (FASTENER negates errors, so a score is ``-error``, MAE or RMSE): a size qualifies if
    ``score >= best - tolerance * |best|``. ``tolerance=0`` gives the size of the best subset (the smallest, on ties).
    """
    if not scores:
        raise ValueError("empty Pareto front")
    best = max(scores.values())
    threshold = best - tolerance * abs(best)
    return min(size for size, score in scores.items() if score >= threshold)


def _fastener_one(
    X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, y_eval: np.ndarray, proto: Any,
    fs: dict[str, Any], seed: int,
) -> tuple[list[int], dict[str, Any]]:
    """FASTENER on one horizon's rows; returns the chosen column indices and a description of the Pareto front.

    Module-level and self-contained so it gives the same answer in any worker process. FASTENER draws from numpy's
    *global* RNG (``Config`` seeds it), so the caller's state is saved and restored: a serial run in the parent
    process must not disturb it. Its log folder is a fresh directory that FASTENER creates itself and that is removed
    afterwards (it holds a pickle of the optimizer, training rows included).
    """
    from foundation_models import fastener_support as fsup

    opts = fs["fastener"]
    n = X_fit.shape[1]
    root = Path(tempfile.mkdtemp(prefix="fastener_"))
    rng_state = np.random.get_state()
    try:
        config = fsup.Config(
            output_folder=str(root / "run"),  # absolute (FASTENER prefixes "log/" to a relative one) and not yet there
            random_seed=seed,
            number_of_rounds=int(opts["number_of_rounds"]),
            max_model_fits=None if opts["max_model_fits"] is None else int(opts["max_model_fits"]),
            dump_generation_logs=False,
        )
        optimizer = fsup.EntropyOptimizer(
            fsup.CloneFactory(proto), X_fit, y_fit, fsup.Evaluator(X_eval, y_eval, opts["metric"]), n,
            fsup.RandomEveryoneWithEveryone(
                pool_size=int(opts["pool_size"]), mating_strategy=fsup.RegressionMating(seed=seed)
            ),
            fsup.RandomFlipMutationStrategy(float(opts["mutation_prob"] or 1.0 / n)),
            initial_genes=[[i] for i in range(n)],
            config=config,
        )
        with contextlib.redirect_stdout(io.StringIO()):  # it prints every round
            optimizer.mainloop()
    finally:
        np.random.set_state(rng_state)
        if opts["keep_logs"]:
            print(f"[feature selection] FASTENER log kept in {root}")
        else:
            shutil.rmtree(root, ignore_errors=True)

    front = optimizer.pareto_front
    scores = {int(size): float(item.result.score) for size, item in front.items()}
    size = pareto_choice(scores, float(opts["pareto_tolerance"]))
    chosen = [int(i) for i in np.flatnonzero(front[size].genes)]
    return chosen, {
        "size": size,
        "metric": opts["metric"],
        "error": -scores[size],
        "best_error": -max(scores.values()),
        "front": {str(s): -v for s, v in sorted(scores.items())},  # subset size -> validation error (the metric)
        "model_fits": int(optimizer.model_fits),
        "stop_reason": optimizer.stop_reason,
        "n_fit_rows": int(len(y_fit)),
        "n_eval_rows": int(len(y_eval)),
    }


def _subsample(rows: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(rows, size=size, replace=False)) if len(rows) > size else rows


def run_fastener(
    train: pd.DataFrame,
    covariates: dict[str, list[str]],
    spec: dict[str, Any] | None,
    fs: dict[str, Any],
    horizon_max: int,
    seed: int,
    proto: Any,
    n_jobs: int | None = None,
) -> FeatureSelection:
    """FASTENER on the training frame (one search per horizon) and the union of the chosen features.

    ``proto`` is the unfitted estimator of the model being selected for (its own pipeline: scaler + ridge, or
    lightgbm); every candidate subset is scored by fitting a copy of it. Per horizon the pooled training rows are
    split chronologically per station: the last ``fastener.val_tail_days`` days are the scoring set and the rows
    whose target day falls inside it (the last ``h`` days before it) are left out of the fit, so nothing leaks.
    Both sets are subsampled to ``max_rows`` in the parent, in horizon order, so the result does not depend on
    ``n_jobs``. Horizons run in worker processes with one thread each, like :func:`run_boruta`.
    """
    import foundation_models.fastener_support  # noqa: F401  (fail early, in the parent, if FASTENER cannot be imported)

    start = time.time()
    tail = int(fs["fastener"]["val_tail_days"])
    train = train.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    X_all = build_features(train, covariates, spec)
    targets = horizon_targets(train, horizon_max, fs["target_transform"])
    horizons = list(fs["horizons"] or range(1, horizon_max + 1))
    rng = np.random.default_rng(seed)
    age = (train.groupby("unique_id")["ds"].transform("max") - train["ds"]).dt.days.to_numpy()  # days before the end

    tasks = []
    for h in horizons:
        y = targets[f"target_h{h}"].to_numpy()
        known = ~np.isnan(y)
        fit_rows = np.flatnonzero(known & (age >= tail + h))
        eval_rows = np.flatnonzero(known & (age < tail))
        if len(fit_rows) == 0 or len(eval_rows) == 0:
            raise ValueError(
                f"FASTENER horizon {h}: {len(fit_rows)} fit rows and {len(eval_rows)} scoring rows; the training "
                f"window is too short for fastener.val_tail_days={tail}"
            )
        fit_rows, eval_rows = (_subsample(r, int(fs["max_rows"]), rng) for r in (fit_rows, eval_rows))
        tasks.append((
            X_all.iloc[fit_rows].to_numpy(float), y[fit_rows], X_all.iloc[eval_rows].to_numpy(float), y[eval_rows],
        ))

    jobs = max(1, min(len(horizons), default_jobs() if n_jobs is None else n_jobs))
    results = Parallel(n_jobs=jobs, backend="loky", inner_max_num_threads=1)(
        delayed(_fastener_one)(*task, proto, fs, seed) for task in tasks
    )
    columns = list(X_all.columns)
    accepted_by_h: dict[int, list[str]] = {}
    details: dict[str, Any] = {}
    for h, (chosen, info) in zip(horizons, results, strict=True):
        accepted_by_h[h] = [columns[i] for i in chosen]
        details[str(h)] = info
        print(f"[feature selection] h={h}: {len(chosen)}/{len(columns)} features chosen by FASTENER "
              f"({info['metric'].upper()} {info['error']:.4f}, best {info['best_error']:.4f}; {info['model_fits']} fits, "
              f"{info['stop_reason']})")

    kept = set().union(*accepted_by_h.values())
    features = [c for c in columns if c in kept] or [c for c in FALLBACK_FEATURES if c in columns]
    return FeatureSelection(
        features=features,
        covariates=raw_units(features, covariates),
        per_horizon=accepted_by_h,
        n_candidates=len(columns),
        seconds=time.time() - start,
        method="fastener",
        details=details,
    )


def _search_prototype(
    model_cls: type, cfg: dict[str, Any], covariates: dict[str, list[str]], horizon_max: int, seed: int,
    fs: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """The unfitted estimator FASTENER scores subsets with, and the parameters it was built from.

    It is the model's own pipeline (``TabularForecaster._pipeline``: scaler + regressor) with the model's configured
    parameters, plus the cheaper ``fastener.search_params`` of that model for the search only, and without
    ``select_k`` (the selection replaces it). Selection runs before tuning, so these are the untuned parameters."""
    params = {
        **(cfg.get("model", {}).get("params") or {}),
        **(fs["fastener"]["search_params"].get(model_cls.name) or {}),
        "select_k": None,
    }
    return model_cls({"params": params}, horizon_max, covariates, seed)._pipeline(), params


def _cache_key(
    dataset: str, train: pd.DataFrame, covariates: dict[str, list[str]], spec: dict[str, Any] | None,
    fs: dict[str, Any], horizon_max: int, seed: int, extra: dict[str, Any] | None = None,
) -> str:
    """Hash of everything the selection depends on. Each method leaves out the other's settings (so they cannot
    invalidate its cache; a Boruta key is the same as before FASTENER existed); ``extra`` carries what a method
    needs beyond the config (FASTENER: the model and the parameters it is searched with)."""
    span = train.groupby("unique_id")["ds"].agg(["min", "max", "size"])
    other = _FASTENER_ONLY if fs["method"] == "boruta_shap" else _BORUTA_ONLY
    fs_key = {k: v for k, v in fs.items() if k not in ("enabled", "cache", *other)}
    if fs["method"] == "fastener":
        fs_key["fastener"] = {k: v for k, v in fs["fastener"].items() if k not in ("keep_logs", "search_params")}
    payload = {
        "dataset": dataset,
        "stations": {uid: [str(r["min"]), str(r["max"]), int(r["size"])] for uid, r in span.iterrows()},
        "covariates": covariates,
        "spec": {**DEFAULT_SPEC, **(spec or {})},
        "fs": fs_key,
        "horizon_max": horizon_max,
        "seed": seed,
        **({"extra": extra} if extra else {}),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def select_features(
    dataset: str,
    train: pd.DataFrame,
    covariates: dict[str, list[str]],
    cfg: dict[str, Any],
    cache_root: Path = RESULTS_DIR,
    engineered: bool = True,
    model_cls: type | None = None,
) -> FeatureSelection:
    """Selection (``feature_selection.method``) for ``cfg`` on the training frame, read from / written to the cache.

    ``engineered=True`` (Ridge, LightGBM) selects among the model's own engineered features (its ``features``
    spec: lags, rolling means, ...). ``engineered=False`` (models that take raw covariates) selects among the
    raw columns only (``RAW_SPEC``). The spec is part of the cache key, so the two kinds never share an entry.

    Boruta is shared by every model of a family. FASTENER scores subsets with the model itself, so it needs
    ``model_cls`` (a model with engineered features), and its cache entry is per model and parameters.
    """
    fs = feature_selection_config(cfg)
    spec = cfg.get("model", {}).get("features") if engineered else RAW_SPEC
    horizon_max, seed = cfg["horizon_max"], cfg["seed"]

    proto, extra = None, None
    if fs["method"] == "fastener":
        if not (engineered and getattr(model_cls, "engineered_features", False)):
            raise ValueError(
                "feature_selection.method=fastener selects for one model at a time and only applies to the models "
                f"with engineered features (ridge, lightgbm), not to {getattr(model_cls, 'name', model_cls)!r}"
            )
        proto, params = _search_prototype(model_cls, cfg, covariates, horizon_max, seed, fs)
        extra = {"model": model_cls.name, "params": params}

    def compute() -> FeatureSelection:
        if proto is not None:
            return run_fastener(train, covariates, spec, fs, horizon_max, seed, proto)
        return run_boruta(train, covariates, spec, fs, horizon_max, seed)

    key = _cache_key(dataset, train, covariates, spec, fs, horizon_max, seed, extra)
    path = cache_root / "_cache" / "feature_selection" / f"{key}.json"

    if not fs["cache"]:
        sel = compute()
        sel.key = key
        return sel

    path.parent.mkdir(parents=True, exist_ok=True)
    # One lock per key: a run that needs a selection another run is computing waits and then reads it, instead of
    # computing it twice. The OS drops the lock when its process dies, so an interrupted run leaves none behind.
    lock = FileLock(path.with_suffix(".lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        print(f"[feature selection] waiting for another run that computes selection {key} ...", flush=True)
        lock.acquire()
    try:
        if path.exists():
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
                method=saved.get("method", "boruta_shap"),  # entries written before FASTENER have neither field
                details=saved.get("details", {}),
            )
        sel = compute()
        sel.key = key
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # write + rename: a reader never sees half a file
        tmp.write_text(json.dumps(sel.to_dict(), indent=2))
        os.replace(tmp, path)
        return sel
    finally:
        lock.release()


def model_cfg_with_selection(model_cls: type, model_cfg: dict[str, Any], sel: FeatureSelection) -> dict[str, Any]:
    """Copy of ``model_cfg`` carrying the accepted engineered features, for models that build them."""
    out = copy.deepcopy(model_cfg)
    if getattr(model_cls, "engineered_features", False):
        out["selected_features"] = list(sel.features)
    return out
