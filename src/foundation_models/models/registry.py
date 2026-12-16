"""Model name -> class. Imports are lazy so e.g. ridge never pulls in torch."""

from __future__ import annotations

import importlib

from foundation_models.models.base import BaseForecaster

_REGISTRY: dict[str, str] = {
    "naive": "foundation_models.models.naive:NaiveForecaster",
    "ridge": "foundation_models.models.tabular:RidgeForecaster",
    "lightgbm": "foundation_models.models.tabular:LightGBMForecaster",
    "nhits": "foundation_models.models.neural:NHITSForecaster",
    "tft": "foundation_models.models.neural:TFTForecaster",
    "timesfm": "foundation_models.models.timesfm:TimesFM3Forecaster",
    "chronos2": "foundation_models.models.chronos:Chronos2Forecaster",
    "chronos2_lora": "foundation_models.models.chronos:Chronos2FineTunedForecaster",
    "chronos2_full": "foundation_models.models.chronos:Chronos2FineTunedForecaster",
}

MODEL_NAMES = list(_REGISTRY)


def get_model_class(name: str) -> type[BaseForecaster]:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Available: {MODEL_NAMES}")
    module, cls = _REGISTRY[name].split(":")
    return getattr(importlib.import_module(module), cls)
