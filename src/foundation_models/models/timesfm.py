"""TimesFM 3.0 (Google): zero-shot forecasting with native covariate support.

Observed weather -> ``past_only_covariates`` (shape ``(n_obs, L)``).
Weather-forecast variables -> ``past_future_covariates`` (shape ``(n_fc, L + H)``): forecasts of a
date-hashed lead 1..H over the context (config ``history_lead``) followed by the forecasts issued at the
origin for the next H days.

NOTE: the TimesFM 3.0 pretrained weights are released under a non-commercial license.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from foundation_models.models.base import BaseForecaster
from foundation_models.models.windows import OriginWindow, WindowBuilder, parse_context_length


class TimesFM3Forecaster(BaseForecaster):
    name = "timesfm"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from timesfm3 import TimesFM3Forecaster as _Forecaster

            self._model = _Forecaster.from_pretrained(
                self.params.get("checkpoint", "google/timesfm-3.0-pytorch"),
                device=self.params.get("device"),
            )
        return self._model

    def predict(self, history: pd.DataFrame, origins: pd.DataFrame) -> pd.DataFrame:
        context_length = parse_context_length(self.params.get("context_length", 512))  # None = whole history
        batch_size = int(self.params.get("batch_size", 32))
        builder = WindowBuilder(
            history, self.covariates, self.horizon_max, context_length,
            history_lead=self.cfg.get("history_lead", "random"),
        )
        has_obs, has_fc = bool(builder.obs_cols), bool(builder.fc_vars)

        outputs: list[np.ndarray] = []
        for windows in builder.iter_batches(origins, batch_size):
            kwargs = {}
            if has_obs:
                kwargs["past_only_covariates"] = [self._past_only(w) for w in windows]
            if has_fc:
                kwargs["past_future_covariates"] = [self._past_future(w) for w in windows]
            results = self.model.predict_batch(
                contexts=[w.y.astype(np.float32) for w in windows],
                horizon=self.horizon_max,
                use_znorm=bool(self.params.get("use_znorm", False)),
                **kwargs,
            )
            outputs.extend(np.asarray(r.forecast, dtype=float).reshape(-1)[: self.horizon_max] for r in results)
        return self.forecast_frame(origins, np.stack(outputs))

    @staticmethod
    def _past_only(w: OriginWindow) -> np.ndarray:
        return w.obs.T.astype(np.float32)  # (n_obs, L)

    @staticmethod
    def _past_future(w: OriginWindow) -> np.ndarray:
        return np.concatenate([w.fc_past, w.fc_future], axis=0).T.astype(np.float32)  # (n_fc, L + H)
