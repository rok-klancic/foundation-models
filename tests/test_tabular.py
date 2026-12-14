import numpy as np
import pandas as pd
import pytest

from conftest import make_frame
from foundation_models.evaluation import PREDICTION_COLUMNS, attach_truth, score
from foundation_models.features import horizon_targets
from foundation_models.models.tabular import LightGBMForecaster, RidgeForecaster
from foundation_models.parallel import n_jobs, physical_cores
from foundation_models.splits import build_protocol, restrict_to_windows

CASES = [
    (RidgeForecaster, {"params": {"alpha": 1.0}}),
    (LightGBMForecaster, {"params": {"n_estimators": 20, "num_leaves": 4, "min_child_samples": 5}}),
]


@pytest.mark.parametrize("cls,model_cfg", CASES)
@pytest.mark.parametrize("groups", [[], ["weather_obs"], ["weather_obs", "weather_forecast"]])
def test_fit_predict_contract(cls, model_cfg, groups, frame, cfg, covariates):
    p = build_protocol(frame, cfg)
    model = cls(model_cfg, 5, {g: covariates[g] for g in groups}, 0).fit(p.train_val)
    preds = model.predict(frame, p.test_origins)
    assert list(preds.columns) == PREDICTION_COLUMNS
    assert len(preds) == len(p.test_origins) * 5
    assert np.isfinite(preds["y_hat"]).all()
    # a random walk is hard to beat, but a sane model must not be wildly off
    scored = attach_truth(restrict_to_windows(preds, p.test_windows), frame)
    assert score(scored, ["r2"])["r2"].mean() > 0.5


@pytest.mark.parametrize("cls,model_cfg", CASES)
def test_no_future_leakage(cls, model_cfg, frame, cfg, covariates):
    """Forecasts for an origin must not change if everything after the origin is scrambled."""
    p = build_protocol(frame, cfg)
    model = cls(model_cfg, 5, covariates, 0).fit(p.train_val)
    origin = p.test_origins.iloc[[10]]
    before = model.predict(frame, origin)

    cutoff = origin["cutoff"].iloc[0]
    tampered = frame.copy()
    future = (tampered["unique_id"] == origin["unique_id"].iloc[0]) & (tampered["ds"] > cutoff)
    num_cols = [c for c in tampered.columns if c not in ("unique_id", "ds")]
    tampered.loc[future, num_cols] = 12345.0
    after = model.predict(tampered, origin)
    assert np.allclose(before["y_hat"], after["y_hat"])


FILLED_DAYS = pd.date_range("2015-03-01", periods=4)


def _with_filled_days(frame: pd.DataFrame) -> pd.DataFrame:
    """Station "a" has four gap-filled days (``y_observed`` False); everything else was measured."""
    out = frame.assign(y_observed=True)
    out.loc[(out["unique_id"] == "a") & out["ds"].isin(FILLED_DAYS), "y_observed"] = False
    return out


@pytest.mark.parametrize("transform", ["diff", "level"])
def test_filled_target_days_are_not_training_labels(frame, transform):
    masked = horizon_targets(_with_filled_days(frame), 5, transform)
    plain = horizon_targets(frame, 5, transform)
    for h in range(1, 6):
        col = f"target_h{h}"
        newly_nan = (masked[col].isna() & plain[col].notna()).to_numpy()
        # exactly the origins whose target day t+h is a filled day lose their label
        expected = ((frame["unique_id"] == "a") & frame["ds"].isin(FILLED_DAYS - pd.Timedelta(days=h))).to_numpy()
        assert np.array_equal(newly_nan, expected)
        assert np.allclose(masked[col][~newly_nan], plain[col][~newly_nan], equal_nan=True)


def test_fit_on_a_frame_with_filled_days(frame, cfg, covariates):
    filled = _with_filled_days(frame)
    p = build_protocol(filled, cfg)
    model = RidgeForecaster({"params": {"alpha": 1.0}}, 5, covariates, 0).fit(p.train_val)
    preds = model.predict(filled, p.test_origins)
    assert list(preds.columns) == PREDICTION_COLUMNS
    assert np.isfinite(preds["y_hat"]).all()


def test_global_scope_and_feature_selection(frame, cfg, covariates):
    p = build_protocol(frame, cfg)
    model_cfg = {"scope": "global", "params": {"alpha": 1.0, "select_k": 10}}
    model = RidgeForecaster(model_cfg, 5, covariates, 0).fit(p.train_val)
    preds = model.predict(frame, p.test_origins)
    assert set(model._models) == {"__global__"}
    assert np.isfinite(preds["y_hat"]).all()


def test_lightgbm_params_reach_the_regressor():
    default = LightGBMForecaster({"params": {}}, 5, {}, 7).make_regressor()
    assert default.subsample_freq == 1 and default.max_depth == -1 and default.random_state == 7  # subsample is active
    tuned = LightGBMForecaster({"params": {"num_leaves": 9, "min_child_samples": 33, "reg_lambda": 2.5}}, 5, {}, 0).make_regressor()
    assert (tuned.num_leaves, tuned.min_child_samples, tuned.reg_lambda) == (9, 33, 2.5)


# ---------------------------------------------------------------------------------------------- parallel fits
PARALLEL_CASES = [
    (RidgeForecaster, {"params": {"alpha": 1.0}}),
    (RidgeForecaster, {"scope": "global", "params": {"alpha": 1.0, "select_k": 10}}),
    (LightGBMForecaster, {"params": {"n_estimators": 20, "num_leaves": 4, "min_child_samples": 5}}),
]


@pytest.mark.parametrize("cls,model_cfg", PARALLEL_CASES)
def test_parallel_fit_matches_serial_exactly(cls, model_cfg, monkeypatch, cfg):
    """The (station, horizon) fits are independent, so the worker count must not change a single prediction."""
    frame = make_frame(stations=("a", "b", "c", "d"))
    groups = {"weather_obs": ["precipitation", "temperature_avg"]}
    p = build_protocol(frame, cfg)

    def predict(jobs: str) -> pd.DataFrame:
        monkeypatch.setenv("FM_N_JOBS", jobs)
        return cls(model_cfg, 5, groups, 0).fit(p.train_val).predict(frame, p.test_origins)

    serial, parallel = predict("1"), predict("3")
    pd.testing.assert_frame_equal(serial, parallel, check_exact=True)


def test_lightgbm_fits_are_single_threaded_by_default_and_params_still_win():
    assert LightGBMForecaster({"params": {}}, 5, {}, 0).make_regressor().n_jobs == 1
    assert LightGBMForecaster({"params": {"n_jobs": 4}}, 5, {}, 0).make_regressor().n_jobs == 4


def test_n_jobs_reads_the_environment(monkeypatch):
    monkeypatch.delenv("FM_N_JOBS", raising=False)
    assert n_jobs() == physical_cores() >= 1  # unset: the whole machine, as LightGBM's n_jobs=-1 used to
    monkeypatch.setenv("FM_N_JOBS", "6")
    assert n_jobs() == 6
    monkeypatch.setenv("FM_N_JOBS", "junk")
    assert n_jobs() == physical_cores()
