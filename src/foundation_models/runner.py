"""Run one experiment: (dataset, model) -> results/<dataset>/<model>/<run>/."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pandas as pd

from foundation_models.config import load_config
from foundation_models.data.load import covariate_groups, load_dataset
from foundation_models.evaluation import attach_truth, score, summarize
from foundation_models.feature_selection import (
    feature_selection_config,
    model_cfg_with_selection,
    select_features,
)
from foundation_models.models.registry import get_model_class
from foundation_models.parallel import n_jobs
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

    # Feature selection (Boruta, or FASTENER per model), fitted on the training window only (so it never sees
    # validation or test rows) and cached on disk: Boruta is shared by every model with the same dataset and
    # covariate set, a FASTENER selection belongs to one model.
    # ``selected_features`` goes to the model only, not into the saved config.
    selection = None
    if feature_selection_config(cfg)["enabled"] and model_cls.uses_features and (
        covariates or model_cls.engineered_features
    ):
        selection = select_features(
            dataset, protocol.train, covariates, cfg, cache_root=results_root, engineered=model_cls.engineered_features,
            model_cls=model_cls,
        )
        covariates = selection.covariates
        print(f"[{dataset}/{model}] {selection.method}: {selection.summary()}")

    def with_selection(model_cfg: dict) -> dict:
        return model_cfg_with_selection(model_cls, model_cfg, selection) if selection else copy.deepcopy(model_cfg)

    steps_info: dict = {}
    if cfg["tuning"]["enabled"]:
        best, steps_info = tune(model_cls, {**cfg, "model": with_selection(cfg["model"])}, df, protocol, covariates)
        cfg = copy.deepcopy(cfg)
        cfg["model"]["params"] = {**cfg["model"].get("params", {}), **best}

    # Models that early-stop are refitted on train + validation for a fixed number of steps: the median
    # stopping step of the best tuning trials, or (untuned) the stopping step of one early-stopped fit that
    # holds the validation window out. The step count goes to the model only, not into the saved config.
    # Fine-tuned foundation models (``refit_after_early_stop = False``) skip the refit: see below.
    model_cfg = with_selection(cfg["model"])
    use_early_stopped = getattr(model_cls, "early_stopping", False) and not getattr(model_cls, "refit_after_early_stop", True)
    run_dir = None
    if use_early_stopped:
        # Fine-tuned foundation models: one fit on the training window that early-stops on the validation window;
        # the early-stopped model is the final model (no refit on train + validation).
        forecaster = model_cls(model_cfg, cfg["horizon_max"], covariates, cfg["seed"])
        if save:
            # The run folder exists from the start so the model can append its training curves to it as it goes
            # (they survive a crash; without summary.csv / metrics.csv the folder counts as unfinished).
            run_dir = new_run_dir(dataset, model, cfg.get("tag", ""), results_root)
            forecaster.log_dir = run_dir
            print(f"[{dataset}/{model}] training curves are written to {run_dir}")
        forecaster.fit(protocol.train_val, val_size=cfg["split"]["val_len"])
        steps_info = {"final_steps": int(forecaster.best_step or 0), "source": "early_stop_no_refit"}
        print(f"[{dataset}/{model}] early-stopped model kept (best step {steps_info['final_steps']}, no refit)")
    elif getattr(model_cls, "early_stopping", False):
        if not steps_info.get("final_steps"):
            probe = model_cls(model_cfg, cfg["horizon_max"], covariates, cfg["seed"])
            probe.fit(protocol.train_val, val_size=cfg["split"]["val_len"])
            if not probe.best_step:
                raise RuntimeError("Early stopping found no finite validation loss; the model diverged (check lr/scaler)")
            steps_info = {"final_steps": int(probe.best_step), "source": "early_stop_fit"}
        model_cfg["params"] = {**model_cfg.get("params", {}), "max_steps": int(steps_info["final_steps"])}
        print(f"[{dataset}/{model}] refit on train+val for {steps_info['final_steps']} steps ({steps_info['source']})")

    if not use_early_stopped:
        forecaster = model_cls(model_cfg, cfg["horizon_max"], covariates, cfg["seed"])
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

    if save:
        if run_dir is None:
            run_dir = new_run_dir(dataset, model, cfg.get("tag", ""), results_root)
        params = {
            "model_params": forecaster.get_params(),
            **({"final_steps": steps_info["final_steps"], "final_steps_source": steps_info["source"]} if steps_info else {}),
            "fit_seconds": round(fit_seconds, 2),
            "predict_seconds": round(predict_seconds, 2),
            "n_jobs": n_jobs(),  # CPU workers of the parallel fits (FM_N_JOBS); timings depend on it
            "n_stations": int(n_stations),
            "n_val_origins": int(len(protocol.val_origins)),
            "n_test_origins": int(len(protocol.test_origins)),
            "n_scored": int(len(scored)),
            "n_unobserved_dropped": int(n_unobserved_dropped),
            **({"n_features_selected": len(selection.features),
                "selected_covariates": selection.covariates} if selection else {}),
        }
        save_run(run_dir, cfg, params, per_station, summary, scored)
        if selection:
            (run_dir / "feature_selection.json").write_text(json.dumps(selection.to_dict(), indent=2))
        print(f"[{dataset}/{model}] saved to {run_dir}")
    return summary, run_dir

