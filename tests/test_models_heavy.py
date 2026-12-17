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


_FT_PARAMS = {"context_length": 64, "train_batch_size": 8, "max_steps_cap": 4, "val_check_steps": 2,
              "early_stop_patience_steps": 5, "val_origin_stride": 20, "max_steps": 3, "batch_size": 8}


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["lora", "full"])
@pytest.mark.parametrize("groups", [[], ["weather_obs", "weather_forecast"]])
def test_chronos2_finetune_smoke(mode, groups, frame, cfg, covariates, tmp_path):
    import pandas as pd

    from foundation_models.models.chronos import Chronos2FineTunedForecaster

    p = build_protocol(frame, cfg)
    model = Chronos2FineTunedForecaster({"name": f"chronos2_{mode}", "params": {**_FT_PARAMS, "finetune_mode": mode}}, 5,
                                        {g: covariates[g] for g in groups}, 0)
    model.log_dir = tmp_path
    model.fit(p.train_val, val_size=cfg["split"]["val_len"])
    assert pd.read_csv(tmp_path / "train_loss.csv")["step"].tolist() == [1, 2, 3, 4]  # the loss of every step, live
    assert pd.read_csv(tmp_path / "val_curve.csv")["step"].tolist() == [0, 2, 4]
    assert [s for s, _ in model.train_loss] == [1, 2, 3, 4]
    assert model.best_step in (0, 2, 4) and model.best_step <= model.stopped_step <= 4
    assert np.isfinite(model.best_val_mae) and np.isfinite(model.zero_shot_val_mae)
    assert model.best_val_mae <= model.zero_shot_val_mae  # step 0 is a candidate
    assert [s for s, _ in model.val_curve] == [0, 2, 4]
    assert {"best_step", "stopped_step", "best_val_mae", "zero_shot_val_mae", "val_curve"} <= set(model.get_params())
    origins = _few_origins(p)
    _check(model.predict(frame, origins), origins)

    plain = Chronos2FineTunedForecaster({"name": f"chronos2_{mode}", "params": {**_FT_PARAMS, "finetune_mode": mode}}, 5,
                                        {g: covariates[g] for g in groups}, 0).fit(p.train_val)  # max_steps, no validation
    assert plain.best_step is None and "best_step" not in plain.get_params()
    _check(plain.predict(frame, origins), origins)


@pytest.mark.slow
@pytest.mark.parametrize("groups", [[], ["weather_obs", "weather_forecast"]])
def test_timesfm_smoke(groups, frame, cfg, covariates):
    from foundation_models.models.timesfm import TimesFM3Forecaster

    p = build_protocol(frame, cfg)
    model = TimesFM3Forecaster({"params": {"context_length": 128, "batch_size": 8}}, 5,
                               {g: covariates[g] for g in groups}, 0)
    origins = _few_origins(p)
    _check(model.predict(frame, origins), origins)


# ---------------------------------------------------------------------------------- early stopping / tuning
_ES_PARAMS = {"input_size": 32, "batch_size": 4, "max_steps_cap": 60, "val_check_steps": 10, "early_stop_patience_steps": 2}


@pytest.mark.parametrize("cls_name,model_cfg", [
    ("NHITSForecaster", {"params": {**_ES_PARAMS, "mlp_width": 16}}),
    ("TFTForecaster", {"params": {**_ES_PARAMS, "hidden_size": 16, "n_head": 2}}),
])
def test_neural_early_stopping_keeps_best_weights(cls_name, model_cfg, frame, cfg, covariates):
    p = build_protocol(frame, cfg)
    model = _neural_model(cls_name, model_cfg, ["weather_obs", "weather_forecast"], covariates)
    model.fit(p.train_val, val_size=cfg["split"]["val_len"])
    assert model.best_step is not None and 0 < model.best_step <= model.stopped_step <= 60
    assert model.best_step % 10 == 0 and np.isfinite(model.best_val_loss)
    assert {"best_step", "stopped_step", "best_val_loss"} <= set(model.get_params())
    origins = _few_origins(p)
    _check(model.predict(frame, origins), origins)
    # without validation rows there is nothing to stop on: no early-stopping attributes
    plain = _neural_model(cls_name, model_cfg, ["weather_obs"], covariates).fit(p.train_val)
    assert plain.best_step is None and "best_step" not in plain.get_params()


def test_nhits_preset_and_tft_attn_dropout_tie(covariates):
    from foundation_models.models.neural import NHITS_PRESETS

    for name, (pool, down) in NHITS_PRESETS.items():
        assert len(pool) == len(down) == 3 and max(pool) <= 16, name
    model = _neural_model("NHITSForecaster", {"params": {"mlp_width": 16, "preset": "p841_f421"}}, [], covariates)._make_model()
    assert list(model.hparams.n_pool_kernel_size) == [8, 4, 1] and list(model.hparams.n_freq_downsample) == [4, 2, 1]
    with pytest.raises(ValueError, match="preset"):
        _neural_model("NHITSForecaster", {"params": {"preset": "nope"}}, [], covariates)._make_model()

    tft = _neural_model("TFTForecaster", {"params": {"hidden_size": 16, "n_head": 2, "dropout": 0.2}}, [], covariates)._make_model()
    assert tft.hparams.dropout == tft.hparams.attn_dropout == 0.2
    tft = _neural_model("TFTForecaster", {"params": {"hidden_size": 16, "n_head": 2, "dropout": 0.2, "attn_dropout": 0.0}}, [], covariates)._make_model()
    assert tft.hparams.attn_dropout == 0.0


def test_neural_optimizer_choice(covariates):
    import torch

    cls = lambda params: _neural_model("NHITSForecaster", {"params": params}, [], covariates)  # noqa: E731
    kw = cls({"weight_decay": 0.05})._common_kwargs()
    assert kw["optimizer"] is torch.optim.AdamW and kw["optimizer_kwargs"] == {"weight_decay": 0.05}
    assert "optimizer" not in cls({"optimizer": "adam"})._common_kwargs()
    with pytest.raises(ValueError, match="optimizer"):
        cls({"optimizer": "sgd"})._common_kwargs()


def test_tune_neural_returns_final_steps(frame, cfg, covariates):
    """A tiny N-HiTS search: trials early-stop on the validation window, the median stopping step comes back."""
    from foundation_models.tuning import tune

    cfg = {**cfg, "tuning": {"enabled": True, "n_trials": 3}}
    cfg["model"] = {
        "params": {**_ES_PARAMS, "mlp_width": 16},
        "search_space": {"learning_rate": {"type": "float", "low": 1e-3, "high": 1e-2, "log": True}},
    }
    cfg["split"] = {**cfg["split"], "origin_stride": 7}
    from foundation_models.models.neural import NHITSForecaster

    p = build_protocol(frame, cfg)
    best, info = tune(NHITSForecaster, cfg, frame, p, {"weather_obs": covariates["weather_obs"]})
    assert "learning_rate" in best
    assert info["source"] == "tuning_top3_median" and 0 < info["final_steps"] <= 60
