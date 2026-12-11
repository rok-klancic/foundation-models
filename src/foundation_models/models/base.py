"""Common interface every model implements.

Contract
--------
* ``fit(data)`` receives a long frame ``unique_id, ds, y, <covariates>`` with all rows the model
  may learn from (the runner never includes test targets). Zero-shot models do nothing.
  Models with ``early_stopping = True`` also accept ``fit(data, val_size=n)``: the last ``n`` rows of every
  series are then not trained on but used to decide when to stop (and which weights to keep).
* ``predict(history, origins)`` receives the full long frame and a frame ``unique_id, cutoff`` of
  forecast origins. For an origin ``t`` the model may use rows with ``ds <= t`` (target and observed
  weather) and the weather *forecasts* stored in the row of day ``t`` -- nothing else. It returns a
  long frame ``unique_id, cutoff, h, ds, y_hat`` with ``h = 1..horizon_max`` and ``ds = cutoff + h``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    #: model config section to read ``params`` from, e.g. ``configs/models/ridge.yaml``
    name: str = "base"
    #: whether ``fit`` can early-stop on the last ``val_size`` rows (see ``neural.py``)
    early_stopping: bool = False
    #: whether the model reads covariates / engineered features at all (False: feature selection is skipped)
    uses_features: bool = True
    #: whether the model builds ``features.build_features`` columns itself and can restrict them to
    #: ``model_cfg["selected_features"]`` (else feature selection only reduces the raw ``covariates``)
    engineered_features: bool = False

    def __init__(
        self,
        model_cfg: dict[str, Any],
        horizon_max: int,
        covariates: dict[str, list[str]],
        seed: int = 42,
    ) -> None:
        """``covariates`` maps group name -> columns, already restricted to the groups the
        model config selected (``weather_obs`` and/or ``weather_forecast``)."""
        self.cfg = model_cfg
        self.params: dict[str, Any] = dict(model_cfg.get("params", {}))
        self.horizon_max = horizon_max
        self.covariates = covariates
        self.seed = seed

    # ------------------------------------------------------------------ interface
    def fit(self, data: pd.DataFrame, val_size: int = 0) -> BaseForecaster:  # noqa: B027  (optional hook)
        """Learn from ``data``. Default: nothing to learn (zero-shot / rule-based models).

        ``val_size`` is only used by models with ``early_stopping = True``; the others ignore it."""
        return self

    @abstractmethod
    def predict(self, history: pd.DataFrame, origins: pd.DataFrame) -> pd.DataFrame:
        """Forecast ``horizon_max`` days ahead from every origin."""

    # ------------------------------------------------------------------ helpers
    def get_params(self) -> dict[str, Any]:
        """Parameters worth recording in ``params.json``."""
        return dict(self.params)

    def forecast_frame(
        self, origins: pd.DataFrame, values: np.ndarray
    ) -> pd.DataFrame:
        """Build the prediction frame from an ``(n_origins, horizon_max)`` array of forecasts."""
        values = np.asarray(values, dtype=float)
        if values.shape != (len(origins), self.horizon_max):
            raise ValueError(f"Expected forecasts of shape {(len(origins), self.horizon_max)}, got {values.shape}")
        h = np.tile(np.arange(1, self.horizon_max + 1), len(origins))
        cutoff = np.repeat(pd.to_datetime(origins["cutoff"]).to_numpy(), self.horizon_max)
        return pd.DataFrame(
            {
                "unique_id": np.repeat(origins["unique_id"].to_numpy(), self.horizon_max),
                "cutoff": cutoff,
                "h": h,
                "ds": cutoff + pd.to_timedelta(h, unit="D"),
                "y_hat": values.reshape(-1),
            }
        )

    @property
    def covariate_columns(self) -> list[str]:
        cols: list[str] = []
        for group_cols in self.covariates.values():
            cols.extend(group_cols)
        return cols
