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


def test_patchtst_smoke(frame, cfg):
    from foundation_models.models.neural import PatchTSTForecaster

    p = build_protocol(frame, cfg)
    cfgm = {"params": {"input_size": 32, "patch_len": 8, "stride": 4, "max_steps": 5, "hidden_size": 16,
                       "linear_hidden_size": 32, "encoder_layers": 1, "n_heads": 2, "batch_size": 4}}
    model = PatchTSTForecaster(cfgm, 5, {}, 0).fit(p.train_val)
    origins = _few_origins(p)
    _check(model.predict(frame, origins), origins)


def test_patchtst_rejects_covariates(covariates):
    from foundation_models.models.neural import PatchTSTForecaster

    with pytest.raises(ValueError, match="does not support"):
        PatchTSTForecaster({"params": {}}, 5, {"weather_obs": covariates["weather_obs"]}, 0)


@pytest.mark.parametrize("use_forecast", [False, True])
def test_itransformer_smoke(use_forecast, frame, cfg, covariates):
    from foundation_models.models.neural import ITransformerForecaster

    p = build_protocol(frame, cfg)
    cov = {"weather_forecast": covariates["weather_forecast"]} if use_forecast else {}
    cfgm = {"forecast_variables": ["fc_tn", "fc_tx"],
            "params": {"input_size": 32, "max_steps": 5, "hidden_size": 16, "d_ff": 32, "e_layers": 1,
                       "n_heads": 2, "batch_size": 4}}
    model = ITransformerForecaster(cfgm, 5, cov, 0).fit(p.train_val)
    origins = _few_origins(p)
    _check(model.predict(frame, origins), origins)


def test_itransformer_rejects_past_covariates(covariates):
    from foundation_models.models.neural import ITransformerForecaster

    with pytest.raises(ValueError, match="does not support"):
        ITransformerForecaster({"params": {}}, 5, {"weather_obs": covariates["weather_obs"]}, 0)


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
