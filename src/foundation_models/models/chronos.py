"""Chronos-2 (Amazon): zero-shot forecasting with past and known-future covariates.

Observed weather is passed as past-only covariates. The weather forecast variables are passed as
known-future covariates: their past values come from forecasts of a date-hashed lead 1..H (config
``history_lead``, so the context has the same forecast noise as the horizon), their future values from
the forecasts issued at the origin (see ``windows.py``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from foundation_models.models.base import BaseForecaster
from foundation_models.models.windows import WindowBuilder, parse_context_length


class Chronos2Forecaster(BaseForecaster):
    name = "chronos2"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            import torch
            from chronos import Chronos2Pipeline

            device = self.params.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
            self._pipeline = Chronos2Pipeline.from_pretrained(
                self.params.get("checkpoint", "amazon/chronos-2"), device_map=device
            )
        return self._pipeline

    def predict(self, history: pd.DataFrame, origins: pd.DataFrame) -> pd.DataFrame:
        context_length = parse_context_length(self.params.get("context_length", 512))  # None = whole history
        batch_size = int(self.params.get("batch_size", 64))
        builder = WindowBuilder(
            history, self.covariates, self.horizon_max, context_length,
            history_lead=self.cfg.get("history_lead", "random"),
        )
        use_covariates = bool(self.obs_names or builder.fc_vars)

        outputs: list[np.ndarray] = []
        for windows in builder.iter_batches(origins, batch_size):
            inputs = [self._to_input(w, builder, use_covariates) for w in windows]
            quantiles, _ = self.pipeline.predict_quantiles(
                inputs,
                prediction_length=self.horizon_max,
                quantile_levels=[0.5],
                batch_size=batch_size,
                context_length=context_length,
            )
            outputs.extend(q[0, :, 0].float().cpu().numpy() for q in quantiles)
        return self.forecast_frame(origins, np.stack(outputs))

    @property
    def obs_names(self) -> list[str]:
        return list(self.covariates.get("weather_obs", []))

    def _to_input(self, w, builder: WindowBuilder, use_covariates: bool) -> dict:
        item: dict = {"target": w.y.astype(np.float32)}
        if not use_covariates:
            return item
        past = {name: w.obs[:, i].astype(np.float32) for i, name in enumerate(builder.obs_cols)}
        past.update({name: w.fc_past[:, i].astype(np.float32) for i, name in enumerate(builder.fc_vars)})
        future = {name: w.fc_future[:, i].astype(np.float32) for i, name in enumerate(builder.fc_vars)}
        item["past_covariates"] = past
        if future:
            item["future_covariates"] = future
        return item
