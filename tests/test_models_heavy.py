"""Smoke tests for the neural and foundation models.

Neural models run with a handful of training steps. Foundation models download their weights, so
they are marked ``slow`` (run with ``pytest -m slow``).
"""

import numpy as np
import pytest

from foundation_models.evaluation import PREDICTION_COLUMNS
from foundation_models.splits import build_protocol


def _check(preds, origins, h=5):
    assert list(preds.columns) == PREDICTION_COLUMNS
    assert len(preds) == len(origins) * h
    assert np.isfinite(preds["y_hat"]).all()


def _few_origins(protocol, n=3):
    return protocol.test_origins.groupby("unique_id").head(n).reset_index(drop=True)


_NEURAL_PARAMS = {"input_size": 32, "max_steps": 5, "batch_size": 4}
NEURAL_CASES = [
    ("NHITSForecaster", {"params": {**_NEURAL_PARAMS, "mlp_width": 16}}),
    ("TFTForecaster", {"params": {**_NEURAL_PARAMS, "hidden_size": 16, "n_head": 2}}),
]
COVARIATE_GROUPS = [[], ["weather_obs"], ["weather_forecast"], ["weather_obs", "weather_forecast"]]


def _neural_model(cls_name, model_cfg, groups, covariates):
    from foundation_models.models import neural

    return getattr(neural, cls_name)(model_cfg, 5, {g: covariates[g] for g in groups}, 0)


@pytest.mark.parametrize("cls_name,model_cfg", NEURAL_CASES)
@pytest.mark.parametrize("groups", COVARIATE_GROUPS)
def test_neural_smoke(cls_name, model_cfg, groups, frame, cfg, covariates):
    p = build_protocol(frame, cfg)
    model = _neural_model(cls_name, model_cfg, groups, covariates).fit(p.train_val)
    origins = _few_origins(p)
    _check(model.predict(frame, origins), origins)


@pytest.mark.parametrize("cls_name,model_cfg", NEURAL_CASES)
def test_neural_legacy_lead_smoke(cls_name, model_cfg, frame, cfg, covariates):
    """``history_lead: 1`` without ``fc_lead`` is the previous behaviour and still runs."""
    legacy = {**model_cfg, "history_lead": 1, "lead_feature": False}
    p = build_protocol(frame, cfg)
    model = _neural_model(cls_name, legacy, ["weather_obs", "weather_forecast"], covariates).fit(p.train_val)
    origins = _few_origins(p)
    _check(model.predict(frame, origins), origins)


@pytest.mark.parametrize("cls_name,model_cfg", NEURAL_CASES)
def test_neural_lead_feature_wiring(cls_name, model_cfg, covariates):
    with_fc = _neural_model(cls_name, model_cfg, ["weather_forecast"], covariates)
    assert with_fc._common_kwargs()["futr_exog_list"] == ["fc_tn", "fc_tx", "fc_lead"]
    for groups in ([], ["weather_obs"]):  # no forecasts -> no lead column either
        assert _neural_model(cls_name, model_cfg, groups, covariates)._common_kwargs()["futr_exog_list"] is None
    legacy = _neural_model(cls_name, {**model_cfg, "lead_feature": False}, ["weather_forecast"], covariates)
    assert legacy._common_kwargs()["futr_exog_list"] == ["fc_tn", "fc_tx"]
    with pytest.raises(ValueError, match="lead_feature"):  # a constant lead in training is out of distribution for fc_lead
        _neural_model(cls_name, {**model_cfg, "history_lead": 1}, ["weather_forecast"], covariates)


@pytest.mark.parametrize("cls_name,model_cfg", NEURAL_CASES)
def test_neural_no_future_leakage(cls_name, model_cfg, frame, cfg, covariates):
    """Forecasts for an origin must not change if everything after the origin is scrambled."""
    p = build_protocol(frame, cfg)
    model = _neural_model(cls_name, model_cfg, ["weather_obs", "weather_forecast"], covariates).fit(p.train_val)
    origin = p.test_origins.iloc[[10]]
    before = model.predict(frame, origin)

    cutoff = origin["cutoff"].iloc[0]
    tampered = frame.copy()
    future = (tampered["unique_id"] == origin["unique_id"].iloc[0]) & (tampered["ds"] > cutoff)
    num_cols = [c for c in tampered.columns if c not in ("unique_id", "ds")]
    tampered.loc[future, num_cols] = 12345.0
    after = model.predict(tampered, origin)
    assert np.allclose(before["y_hat"], after["y_hat"])


@pytest.mark.slow
@pytest.mark.parametrize("groups", [[], ["weather_obs", "weather_forecast"]])
def test_chronos2_smoke(groups, frame, cfg, covariates):
    from foundation_models.models.chronos import Chronos2Forecaster

    p = build_protocol(frame, cfg)
    model = Chronos2Forecaster({"params": {"context_length": 128, "batch_size": 8}}, 5,
                               {g: covariates[g] for g in groups}, 0)
    origins = _few_origins(p)
    _check(model.predict(frame, origins), origins)


@pytest.mark.slow
@pytest.mark.parametrize("groups", [[], ["weather_obs", "weather_forecast"]])
def test_timesfm_smoke(groups, frame, cfg, covariates):
    from foundation_models.models.timesfm import TimesFM3Forecaster

    p = build_protocol(frame, cfg)
    model = TimesFM3Forecaster({"params": {"context_length": 128, "batch_size": 8}}, 5,
                               {g: covariates[g] for g in groups}, 0)
    origins = _few_origins(p)
    _check(model.predict(frame, origins), origins)
