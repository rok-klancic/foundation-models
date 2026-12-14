"""Boruta feature selection: mapping to raw units, the selection itself, the cache and the model wiring."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from foundation_models.data.load import covariate_groups
from foundation_models.feature_selection import (
    RAW_SPEC,
    feature_selection_config,
    model_cfg_with_selection,
    raw_units,
    run_boruta,
    select_features,
)
from foundation_models.models.naive import NaiveForecaster
from foundation_models.models.tabular import LightGBMForecaster, RidgeForecaster
from foundation_models.runner import run_experiment
from foundation_models.splits import build_protocol

FAST = {  # a Boruta run that takes a few seconds on the synthetic frame
    "enabled": True, "n_trials": 20, "max_rows": 2000, "horizons": [1],
    "estimator": {"n_estimators": 40, "num_leaves": 7},
}


def signal_frame(n_days: int = 800, stations: tuple[str, ...] = ("a", "b"), seed: int = 1) -> pd.DataFrame:
    """``y_{t+1} - y_t = precipitation_t + noise``: only ``precipitation`` helps the 1-day-ahead change.

    ``temperature_avg`` and every ``fc_noise_h*`` column are pure noise (named like the real weather columns
    so that ``covariate_groups`` finds them).
    """
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2015-01-01", periods=n_days, freq="D")
    parts = []
    for uid in stations:
        rain = rng.normal(0, 1, n_days)
        step = np.zeros(n_days)
        step[1:] = rain[:-1] + 0.1 * rng.normal(0, 1, n_days - 1)
        df = pd.DataFrame({
            "unique_id": uid, "ds": ds, "y": 100 + np.cumsum(step),
            "precipitation": rain, "temperature_avg": rng.normal(0, 1, n_days),
        })
        for lead in range(6):
            df[f"fc_noise_h{lead}"] = rng.normal(0, 1, n_days)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def sframe() -> pd.DataFrame:
    return signal_frame()


@pytest.fixture(scope="module")
def scov(sframe) -> dict[str, list[str]]:
    groups = covariate_groups(sframe)
    return {g: groups[g] for g in ("weather_obs", "weather_forecast")}


@pytest.fixture(scope="module")
def selection(sframe, scov):
    """Selection among the raw columns, as run for the deep and foundation models."""
    fs = feature_selection_config({"feature_selection": FAST})
    return run_boruta(sframe, scov, RAW_SPEC, fs, 5, 0)


# ---------------------------------------------------------------------------------------------- raw units
def test_raw_units_maps_engineered_features_to_raw_columns(covariates):
    kept = raw_units(["precipitation_lag3", "temperature_avg_ma7", "fc_tn_h2", "y_diff1", "doy_sin"], covariates)
    assert kept["weather_obs"] == ["precipitation", "temperature_avg"]
    # one accepted lead keeps the whole forecast variable (all leads), and nothing of the other variable
    assert kept["weather_forecast"] == [f"fc_tn_h{h}" for h in range(6)]


def test_raw_units_drops_groups_without_accepted_features(covariates):
    assert raw_units(["y_level", "month"], covariates) == {}
    assert list(raw_units(["precipitation"], covariates)) == ["weather_obs"]
    assert raw_units(["precipitation", "fc_tx_h0"], {"weather_obs": covariates["weather_obs"]}) == {
        "weather_obs": ["precipitation"]
    }


def test_feature_selection_config_fills_defaults():
    fs = feature_selection_config({"feature_selection": {"n_trials": 3, "estimator": {"num_leaves": 5}}})
    assert fs["n_trials"] == 3 and fs["pvalue"] == 0.05 and fs["enabled"] is False
    assert fs["estimator"] == {"n_estimators": 200, "num_leaves": 5}
    assert feature_selection_config({})["importance_measure"] == "shap"


# ---------------------------------------------------------------------------------------------- selection
def test_boruta_keeps_the_signal_and_drops_the_noise(selection):
    assert selection.features == ["precipitation"]
    assert selection.covariates == {"weather_obs": ["precipitation"]}  # noise obs column + forecast group gone
    assert selection.n_candidates == 12 and set(selection.per_horizon) == {1}


def test_boruta_on_engineered_features_keeps_the_signal(sframe, scov):
    """Lags 1-10 and rolling means 2-10 give about 50 pure-noise candidates; Boruta is not exact, so a stray
    noise feature (about one in twenty) may be accepted, but the signal must be and the noise must mostly go."""
    fs = feature_selection_config({"feature_selection": FAST})
    sel = run_boruta(sframe, scov, None, fs, 5, 1)
    assert sel.n_candidates == 11 + 2 * (1 + 10 + 9) + 6 + 3  # y_level + 10 diffs, 2 obs columns, forecasts, calendar
    assert "precipitation" in sel.features
    noise = [f for f in sel.features if f.startswith(("fc_noise", "temperature_avg"))]
    assert len(noise) <= 2
    assert "weather_forecast" not in sel.covariates or len(noise) > 0  # the forecast group is all noise


def test_raw_models_select_among_raw_columns_only_and_do_not_share_the_cache(sframe, scov, cfg, tmp_path):
    cfg = {**cfg, "feature_selection": FAST}
    raw = select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path, engineered=False)
    # no lags, rolling means or target differences among the candidates: y_level, 2 obs, 6 forecasts, 3 calendar
    assert raw.n_candidates == 1 + 2 + 6 + 3
    # (a regex, not a substring test: raw columns such as humidity_max contain "_ma")
    assert not any(re.search(r"(_lag\d+|_ma\d+)$|^y_diff\d+$", f) for f in raw.features)
    assert raw.covariates == {"weather_obs": ["precipitation"]}  # signal kept, noise obs column + forecasts dropped

    engineered = select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path)
    assert engineered.n_candidates > raw.n_candidates and engineered.key != raw.key
    assert not select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path, engineered=False).key == engineered.key
    assert select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path, engineered=False).cached


def test_boruta_falls_back_to_one_feature_when_nothing_is_accepted(sframe, scov):
    # a pure random walk: its increments are independent of every feature, so there is nothing to accept
    walk = sframe.assign(y=100 + np.random.default_rng(0).normal(0, 1, len(sframe)).cumsum())
    fs = feature_selection_config({"feature_selection": {**FAST, "tentative_fix": False, "keep_tentative": False}})
    sel = run_boruta(walk, scov, None, fs, 5, 0)
    assert sel.features == ["y_level"]  # never an empty feature set
    assert sel.covariates == {}


def test_selection_is_cached_and_reused(sframe, scov, cfg, tmp_path):
    cfg = {**cfg, "feature_selection": FAST}
    first = select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path)
    assert not first.cached
    files = list((tmp_path / "_cache" / "feature_selection").glob("*.json"))
    assert len(files) == 1

    again = select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path)
    assert again.cached and again.features == first.features and again.covariates == first.covariates
    assert again.per_horizon == first.per_horizon

    other = {**cfg, "feature_selection": {**FAST, "pvalue": 0.01}}  # a different setting is a different entry
    assert select_features("synthetic", sframe, scov, other, cache_root=tmp_path).key != first.key
    assert select_features("synthetic", sframe, {**scov, "weather_forecast": []}, cfg, cache_root=tmp_path).key != first.key


# ---------------------------------------------------------------------------------------------- models
@pytest.mark.parametrize("cls,params", [
    (RidgeForecaster, {"alpha": 1.0}),
    (LightGBMForecaster, {"n_estimators": 20, "num_leaves": 4, "min_child_samples": 5}),
])
def test_tabular_models_use_exactly_the_selected_features(cls, params, frame, cfg, covariates):
    chosen = ["y_level", "y_diff1", "precipitation", "precipitation_ma7", "fc_tn_h0"]
    p = build_protocol(frame, cfg)
    model = cls({"params": params, "selected_features": chosen}, 5, covariates, 0).fit(p.train_val)
    assert all(pipe.n_features_in_ == len(chosen) for pipes in model._models.values() for pipe in pipes)
    preds = model.predict(frame, p.test_origins)
    assert np.isfinite(preds["y_hat"]).all()
    assert list(model._features(frame).columns) == chosen  # in the order given, nothing else


@pytest.mark.parametrize("model", ["ridge", "lightgbm"])
def test_tabular_configs_use_lags_1_to_10_and_rolling_means_2_to_10(model, frame, covariates):
    from foundation_models.config import load_config
    from foundation_models.features import build_features

    spec = load_config("groundwater", model)["model"]["features"]
    assert spec["target_diffs"] == spec["weather_lags"] == list(range(1, 11))
    assert spec["weather_windows"] == list(range(2, 11))
    cols = set(build_features(frame, covariates, spec).columns)
    for col in covariates["weather_obs"]:
        assert {f"{col}_lag{k}" for k in range(1, 11)} <= cols
        assert {f"{col}_ma{w}" for w in range(2, 11)} <= cols
        assert f"{col}_ma1" not in cols and f"{col}_lag11" not in cols
    assert {f"y_diff{k}" for k in range(1, 11)} <= cols
    n_fc = len(covariates["weather_forecast"])
    assert len(cols) == 11 + len(covariates["weather_obs"]) * (1 + 10 + 9) + n_fc + 3  # target, weather, forecasts, calendar


def test_tabular_models_without_selection_use_every_feature(frame, cfg, covariates):
    p = build_protocol(frame, cfg)
    model = RidgeForecaster({"params": {"alpha": 1.0}}, 5, covariates, 0).fit(p.train_val)
    assert model.selected_features is None
    assert model._models["a"][0].n_features_in_ == model._features(frame).shape[1] > 20


def test_selection_composes_with_select_k(frame, cfg, covariates):
    p = build_protocol(frame, cfg)
    cfg_ = {"params": {"alpha": 1.0, "select_k": 50}, "selected_features": ["y_level", "y_diff1", "precipitation"]}
    model = RidgeForecaster(cfg_, 5, covariates, 0).fit(p.train_val)  # select_k > n features must not raise
    assert np.isfinite(model.predict(frame, p.test_origins)["y_hat"]).all()


def test_selected_features_only_injected_into_models_that_build_them(selection):
    base = {"params": {"alpha": 1.0}}
    injected = model_cfg_with_selection(RidgeForecaster, base, selection)
    assert injected["selected_features"] == selection.features and "selected_features" not in base
    assert "selected_features" not in model_cfg_with_selection(NaiveForecaster, base, selection)
    assert NaiveForecaster.uses_features is False and RidgeForecaster.uses_features is True


def test_neural_models_get_the_reduced_covariates(selection):
    from foundation_models.models.neural import NHITSForecaster

    model = NHITSForecaster({"params": {}}, 5, selection.covariates, 0)
    assert model.hist_vars == ["precipitation"]
    assert model.futr_vars == []  # the forecast group had only noise


# ---------------------------------------------------------------------------------------------- runner
def _run(tmp_path, monkeypatch, sframe, extra=()):
    monkeypatch.setattr("foundation_models.runner.load_dataset", lambda name, stations="all": sframe)
    overrides = [
        "model.covariates=[weather_obs,weather_forecast]", "split.val_len=60", "split.test_len=90",
        "feature_selection.enabled=true", "feature_selection.n_trials=20", "feature_selection.horizons=[1]",
        "feature_selection.max_rows=2000", "feature_selection.estimator.n_estimators=40",
        "feature_selection.estimator.num_leaves=7", *extra,
    ]
    return run_experiment("groundwater", "ridge", overrides, results_root=tmp_path)


def test_run_experiment_with_feature_selection(tmp_path, monkeypatch, sframe):
    summary, run_dir = _run(tmp_path, monkeypatch, sframe)
    assert np.isfinite(summary["r2"]).all()

    saved = json.loads((run_dir / "feature_selection.json").read_text())
    assert "precipitation" in saved["features"] and "precipitation" in saved["covariates"]["weather_obs"]
    assert set(saved["covariates"]) <= {"weather_obs", "weather_forecast"}
    assert saved["n_selected"] < saved["n_candidates"] and saved["cached"] is False
    params = json.loads((run_dir / "params.json").read_text())
    assert params["n_features_selected"] == saved["n_selected"]
    assert params["selected_covariates"] == saved["covariates"]

    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["feature_selection"]["enabled"] is True
    assert "selected_features" not in config["model"]  # the model-only injection never reaches the saved config

    # same dataset / covariates / split: Boruta is not repeated (a tag keeps the run folder name unique)
    _, second = _run(tmp_path, monkeypatch, sframe, extra=("tag=again",))
    assert json.loads((second / "feature_selection.json").read_text())["cached"] is True


def test_run_experiment_without_feature_selection_is_unchanged(tmp_path, monkeypatch, sframe):
    monkeypatch.setattr("foundation_models.runner.load_dataset", lambda name, stations="all": sframe)
    overrides = ["model.covariates=[weather_obs]", "split.val_len=60", "split.test_len=90"]
    _, run_dir = run_experiment("groundwater", "ridge", overrides, results_root=tmp_path)
    assert not (run_dir / "feature_selection.json").exists()
    assert "n_features_selected" not in json.loads((run_dir / "params.json").read_text())
    assert not (tmp_path / "_cache").exists()


def test_naive_baseline_skips_feature_selection(tmp_path, monkeypatch, sframe):
    monkeypatch.setattr("foundation_models.runner.load_dataset", lambda name, stations="all": sframe)
    overrides = ["model.covariates=[]", "split.val_len=60", "split.test_len=90", "feature_selection.enabled=true"]
    _, run_dir = run_experiment("groundwater", "naive", overrides, results_root=tmp_path)
    assert not (run_dir / "feature_selection.json").exists() and not (tmp_path / "_cache").exists()


# ---------------------------------------------------------------------------------------------- reporting
def test_reports_keep_runs_with_and_without_feature_selection_apart(tmp_path):
    from foundation_models.reporting import horizon_table, latest_runs

    for stamp, enabled, r2 in (("20260101-000000", False, 0.5), ("20260102-000000", True, 0.7)):
        run = tmp_path / "groundwater" / "ridge" / stamp
        run.mkdir(parents=True)
        cfg = {"model": {"covariates": ["weather_obs"]}, "tuning": {"enabled": False},
               "feature_selection": {"enabled": enabled}}
        (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        (run / "metrics.csv").write_text(f"unique_id,h,r2\na,1,{r2}\n", encoding="utf-8")
    # a run saved before the section existed counts as "without"
    old = tmp_path / "groundwater" / "ridge" / "20251231-000000"
    old.mkdir(parents=True)
    (old / "config.yaml").write_text(yaml.safe_dump({"model": {"covariates": ["weather_obs"]}}), encoding="utf-8")
    (old / "metrics.csv").write_text("unique_id,h,r2\na,1,0.1\n", encoding="utf-8")

    runs = latest_runs(tmp_path)
    assert sorted(runs["feature_selection"]) == [False, True]  # the newest run of each, not just the newest overall
    table = horizon_table(runs, "groundwater", "r2").set_index("feature_selection")
    assert table.loc[False, "h1"] == 0.5 and table.loc[True, "h1"] == 0.7


# ---------------------------------------------------------------------------------------------- parallel / concurrent
def test_parallel_boruta_matches_serial(sframe, scov):
    """Horizons run in worker processes; the subsampled rows are drawn in the parent, so nothing may change."""
    fs = feature_selection_config({"feature_selection": {**FAST, "horizons": [1, 2, 3], "max_rows": 900}})
    assert 900 < len(sframe)  # the rng subsampling path is exercised
    serial = run_boruta(sframe, scov, RAW_SPEC, fs, 5, 0, n_jobs=1)
    parallel = run_boruta(sframe, scov, RAW_SPEC, fs, 5, 0, n_jobs=3)
    assert parallel.per_horizon == serial.per_horizon
    assert parallel.features == serial.features and parallel.covariates == serial.covariates


def test_concurrent_runs_compute_a_selection_once(sframe, scov, cfg, tmp_path, monkeypatch):
    """Two runs that need the same selection: one computes it, the other waits and reads the cache."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    import foundation_models.feature_selection as fsel

    calls = []
    real = fsel.run_boruta

    def slow(*args, **kwargs):
        calls.append(1)
        time.sleep(1.0)
        return real(*args, **kwargs)

    monkeypatch.setattr(fsel, "run_boruta", slow)
    cfg = {**cfg, "feature_selection": FAST}
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(select_features, "synthetic", sframe, scov, cfg, tmp_path) for _ in range(2)]
        results = [f.result() for f in futures]
    assert len(calls) == 1
    assert sorted(r.cached for r in results) == [False, True]
    assert results[0].features == results[1].features
    assert not list((tmp_path / "_cache" / "feature_selection").glob("*.tmp"))
