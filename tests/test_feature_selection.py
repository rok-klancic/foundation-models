"""Boruta feature selection: mapping to raw units, the selection itself, the cache and the model wiring."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from foundation_models.data.load import covariate_groups
from foundation_models.feature_selection import (
    METHODS,
    RAW_SPEC,
    _search_prototype,
    feature_selection_config,
    model_cfg_with_selection,
    pareto_choice,
    raw_units,
    run_boruta,
    run_fastener,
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


# ---------------------------------------------------------------------------------------------- FASTENER
FAST_FASTENER = {  # a FASTENER search that takes a few seconds on the synthetic frame
    "enabled": True, "method": "fastener", "horizons": [1], "max_rows": 1500,
    "fastener": {"number_of_rounds": 8, "max_model_fits": 250, "val_tail_days": 200, "pareto_tolerance": 0.01},
}


def _fastener_fs(**changes):
    return feature_selection_config({"feature_selection": {**FAST_FASTENER, **changes}})


def _proto(model_cls, scov, fs, cfg=None):
    return _search_prototype(model_cls, cfg or {}, scov, 5, 0, fs)[0]


def test_pareto_choice_takes_the_smallest_subset_within_the_tolerance():
    front = {1: -3.6, 2: -3.17, 3: -2.9, 4: -2.534, 5: -2.529, 6: -2.529}  # scores are -error: higher is better
    assert pareto_choice(front, 0.0) == 5  # the best score, the smallest of the tied sizes
    assert pareto_choice(front, 0.01) == 4  # 2.534 <= 2.529 * 1.01
    assert pareto_choice(front, 0.5) == 1  # everything is within 50 %
    assert pareto_choice({3: -1.0}, 0.01) == 3
    with pytest.raises(ValueError):
        pareto_choice({}, 0.01)


def test_feature_selection_config_validates_the_method_and_fills_the_fastener_defaults():
    assert set(METHODS) == {"boruta_shap", "fastener"}
    with pytest.raises(ValueError, match="method"):
        feature_selection_config({"feature_selection": {"method": "lasso"}})
    fs = feature_selection_config({"feature_selection": {"fastener": {"number_of_rounds": 7}}})
    assert fs["fastener"]["number_of_rounds"] == 7 and fs["fastener"]["pool_size"] == 3
    assert fs["method"] == "boruta_shap"
    assert fs["fastener"]["metric"] == "mae"
    assert feature_selection_config({"feature_selection": {"fastener": {"metric": "rmse"}}})["fastener"]["metric"] == "rmse"
    with pytest.raises(ValueError, match="metric"):
        feature_selection_config({"feature_selection": {"fastener": {"metric": "r2"}}})


def test_cli_method_choices_match_the_module():
    from foundation_models.cli import FS_METHODS

    assert set(FS_METHODS) == set(METHODS)


def test_search_prototype_is_the_models_own_pipeline_without_select_k(scov):
    fs = _fastener_fs()
    cfg = {"model": {"params": {"alpha": 5.0, "select_k": 20}}}
    ridge = _proto(RidgeForecaster, scov, fs, cfg)
    assert list(ridge.named_steps) == ["scale", "model"] and ridge.named_steps["model"].alpha == 5.0
    lgbm = _proto(LightGBMForecaster, scov, fs, {"model": {"params": {"n_estimators": 400}}})
    assert lgbm.named_steps["model"].n_estimators == 100  # the cheaper search setting of lightgbm


def test_fastener_keeps_the_signal_and_drops_most_of_the_noise(sframe, scov):
    fs = _fastener_fs()
    sel = run_fastener(sframe, scov, None, fs, 5, 1, _proto(RidgeForecaster, scov, fs))
    assert sel.method == "fastener" and sel.n_candidates > 40
    assert "precipitation" in sel.features
    assert len(sel.features) <= 5  # about 50 candidates, one of them the signal
    info = sel.details["1"]
    assert info["size"] == len(sel.per_horizon[1]) and info["error"] <= info["best_error"] * 1.01 + 1e-12
    assert info["metric"] == "mae"
    assert info["model_fits"] <= 250 and set(info["front"]) >= {str(info["size"])}
    json.dumps(sel.to_dict())  # what the cache and feature_selection.json hold


def test_fastener_leaves_the_callers_numpy_random_state_alone(sframe, scov):
    fs = _fastener_fs()
    np.random.seed(123)
    before = np.random.get_state()
    run_fastener(sframe, scov, None, fs, 5, 1, _proto(RidgeForecaster, scov, fs), n_jobs=1)  # serial: in this process
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_parallel_fastener_matches_serial(sframe, scov):
    fs = _fastener_fs(horizons=[1, 2], max_rows=900)
    proto = _proto(RidgeForecaster, scov, fs)
    serial = run_fastener(sframe, scov, None, fs, 5, 0, proto, n_jobs=1)
    parallel = run_fastener(sframe, scov, None, fs, 5, 0, proto, n_jobs=2)
    assert parallel.per_horizon == serial.per_horizon and parallel.features == serial.features
    assert {h: d["front"] for h, d in parallel.details.items()} == {h: d["front"] for h, d in serial.details.items()}


def test_fastener_rejects_a_training_window_shorter_than_the_scoring_tail(sframe, scov):
    fs = _fastener_fs(fastener={**FAST_FASTENER["fastener"], "val_tail_days": 5000})
    with pytest.raises(ValueError, match="too short"):
        run_fastener(sframe, scov, None, fs, 5, 0, _proto(RidgeForecaster, scov, fs))


def test_fastener_leaves_no_log_folder_behind(sframe, scov, tmp_path, monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    fs = _fastener_fs()
    run_fastener(sframe, scov, None, fs, 5, 0, _proto(RidgeForecaster, scov, fs), n_jobs=1)
    assert not list(tmp_path.glob("fastener_*"))
    kept = _fastener_fs(fastener={**FAST_FASTENER["fastener"], "keep_logs": True})
    run_fastener(sframe, scov, None, kept, 5, 0, _proto(RidgeForecaster, scov, kept), n_jobs=1)
    assert len(list(tmp_path.glob("fastener_*/run/experiment.pickle"))) == 1


def test_fastener_is_per_model_and_only_for_models_with_engineered_features(sframe, scov, cfg, tmp_path):
    cfg = {**cfg, "feature_selection": FAST_FASTENER}
    ridge = select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path, model_cls=RidgeForecaster)
    lgbm = select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path, model_cls=LightGBMForecaster)
    assert ridge.key != lgbm.key and not ridge.cached and not lgbm.cached  # one search each, no shared entry
    again = select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path, model_cls=RidgeForecaster)
    assert again.cached and again.features == ridge.features and again.method == "fastener"
    assert again.details == ridge.details

    for model_cls, engineered in ((None, True), (NaiveForecaster, True), (RidgeForecaster, False)):
        with pytest.raises(ValueError, match="only applies to the models"):
            select_features("synthetic", sframe, scov, cfg, cache_root=tmp_path, engineered=engineered, model_cls=model_cls)


def test_cache_keys_keep_each_method_independent_of_the_other_methods_settings(sframe, scov, cfg, tmp_path):
    def key(method, model_cls=RidgeForecaster, **section):
        fs_cfg = {**cfg, "feature_selection": {**FAST_FASTENER, "method": method, **section}}
        return select_features("synthetic", sframe, scov, fs_cfg, cache_root=tmp_path, model_cls=model_cls, **{}).key

    fastener = key("fastener")
    assert key("boruta_shap") != fastener
    # the other method's settings do not move a key ...
    assert key("fastener", n_trials=7, pvalue=0.5, estimator={"n_estimators": 3}) == fastener
    assert key("fastener", fastener={**FAST_FASTENER["fastener"], "keep_logs": True}) == fastener
    # ... its own do
    assert key("fastener", fastener={**FAST_FASTENER["fastener"], "pareto_tolerance": 0.05}) != fastener
    assert key("fastener", fastener={**FAST_FASTENER["fastener"], "val_tail_days": 150}) != fastener
    assert key("fastener", fastener={**FAST_FASTENER["fastener"], "metric": "rmse"}) != fastener


def test_boruta_cache_key_ignores_the_fastener_section(sframe, scov, cfg, tmp_path):
    """Selections cached before FASTENER existed stay valid: its settings are not part of a Boruta key."""
    base = {**cfg, "feature_selection": FAST}
    first = select_features("synthetic", sframe, scov, base, cache_root=tmp_path)
    other = {**cfg, "feature_selection": {**FAST, "fastener": {"number_of_rounds": 3, "pareto_tolerance": 0.2}}}
    again = select_features("synthetic", sframe, scov, other, cache_root=tmp_path)
    assert again.cached and again.key == first.key and again.method == "boruta_shap" and again.details == {}


def test_run_experiment_with_fastener(tmp_path, monkeypatch, sframe):
    summary, run_dir = _run(tmp_path, monkeypatch, sframe, extra=(
        "feature_selection.method=fastener", "feature_selection.fastener.number_of_rounds=8",
        "feature_selection.fastener.max_model_fits=250", "feature_selection.fastener.val_tail_days=150",
    ))
    assert np.isfinite(summary["r2"]).all()
    saved = json.loads((run_dir / "feature_selection.json").read_text())
    assert saved["method"] == "fastener" and "precipitation" in saved["features"]
    assert saved["details"]["1"]["size"] >= 1 and saved["n_selected"] < saved["n_candidates"]
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["feature_selection"]["method"] == "fastener"


def test_reports_keep_fastener_and_boruta_runs_apart(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from foundation_models.reporting import horizon_table, latest_runs
    from foundation_models.visualization.plots import plot_metric_by_horizon

    runs = (  # a Boruta run saved before FASTENER existed has no ``method`` key
        ("20260101-000000", {"enabled": True}, 0.6),
        ("20260102-000000", {"enabled": True, "method": "fastener"}, 0.8),
        ("20260103-000000", {"enabled": False}, 0.5),
    )
    for stamp, selection, r2 in runs:
        run = tmp_path / "groundwater" / "ridge" / stamp
        run.mkdir(parents=True)
        cfg = {"model": {"covariates": ["weather_obs"]}, "tuning": {"enabled": False}, "feature_selection": selection}
        (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        (run / "metrics.csv").write_text(f"unique_id,h,r2\na,1,{r2}\na,2,{r2}\n", encoding="utf-8")

    latest = latest_runs(tmp_path)
    assert sorted(latest["fs_method"].unique()) == ["boruta_shap", "fastener", "none"]
    table = horizon_table(latest, "groundwater", "r2").set_index("fs_method")
    assert table.loc["boruta_shap", "h1"] == 0.6 and table.loc["fastener", "h1"] == 0.8 and table.loc["none", "h1"] == 0.5
    out = plot_metric_by_horizon(latest, "groundwater", "r2", tmp_path / "plot.pdf")
    assert out.exists()
