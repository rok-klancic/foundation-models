"""Run one experiment: (dataset, model) -> results/<dataset>/<model>/<run>/."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import pandas as pd

from foundation_models.config import load_config
from foundation_models.data.load import covariate_groups, load_dataset
from foundation_models.evaluation import attach_truth, score, summarize
from foundation_models.models.registry import get_model_class
from foundation_models.paths import RESULTS_DIR
from foundation_models.results import new_run_dir, save_run
from foundation_models.splits import build_protocol, restrict_to_windows
from foundation_models.tuning import tune


def select_covariates(df: pd.DataFrame, groups: list[str]) -> dict[str, list[str]]:
    available = covariate_groups(df)
    unknown = set(groups) - set(available)
    if unknown:
        raise ValueError(f"Unknown covariate groups {sorted(unknown)}; available: {sorted(available)}")
    return {g: available[g] for g in groups}


def run_experiment(
    dataset: str,
    model: str,
    overrides: list[str] | None = None,
    results_root: Path = RESULTS_DIR,
    save: bool = True,
) -> tuple[pd.DataFrame, Path | None]:
    """Fit, (optionally tune), predict the test origins and score. Returns (summary, run_dir)."""
    cfg = load_config(dataset, model, overrides)
    df = load_dataset(dataset, cfg["data"].get("stations", "all"))
    protocol = build_protocol(df, cfg)
    covariates = select_covariates(df, cfg["model"].get("covariates", []))
    model_cls = get_model_class(cfg["model"].get("name", model))
    n_stations = df["unique_id"].nunique()
    print(f"[{dataset}/{model}] {n_stations} stations, covariates={list(covariates)}")

    start = time.time()
    if cfg["tuning"]["enabled"]:
        best = tune(model_cls, cfg, df, protocol, covariates)
        cfg = copy.deepcopy(cfg)
        cfg["model"]["params"] = {**cfg["model"].get("params", {}), **best}

    forecaster = model_cls(cfg["model"], cfg["horizon_max"], covariates, cfg["seed"])
    forecaster.fit(protocol.train_val)
    fit_seconds = time.time() - start

    t0 = time.time()
    preds = forecaster.predict(df, protocol.test_origins)
    predict_seconds = time.time() - t0

    in_window = restrict_to_windows(preds, protocol.test_windows)
    scored = attach_truth(in_window, df)
    n_unobserved_dropped = len(in_window) - len(scored)
    if n_unobserved_dropped:
        print(f"[{dataset}/{model}] {n_unobserved_dropped} of {len(in_window)} predictions dropped (unobserved target days)")
    metrics = cfg["metrics"]
    per_station = score(scored, metrics)
    summary = summarize(per_station, metrics)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    run_dir = None
    if save:
        run_dir = new_run_dir(dataset, model, cfg.get("tag", ""), results_root)
        params = {
            "model_params": forecaster.get_params(),
            "fit_seconds": round(fit_seconds, 2),
            "predict_seconds": round(predict_seconds, 2),
            "n_stations": int(n_stations),
            "n_test_origins": int(len(protocol.test_origins)),
            "n_scored": int(len(scored)),
            "n_unobserved_dropped": int(n_unobserved_dropped),
        }
        save_run(run_dir, cfg, params, per_station, summary, scored)
        print(f"[{dataset}/{model}] saved to {run_dir}")
    return summary, run_dir

