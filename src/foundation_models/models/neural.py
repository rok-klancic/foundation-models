"""Deep learning models via neuralforecast: PatchTST and iTransformer.

Both are trained once, globally, on all stations (``fit``) and then applied to every forecast
origin without refitting. Prediction runs once per origin *date* over all stations together.

Covariate support is a property of the neuralforecast implementations, not of this wrapper:

* PatchTST      - univariate, **no exogenous variables** (``weather_obs`` / ``weather_forecast`` rejected)
* iTransformer  - multivariate (stations are the variates), **known-future covariates only**
                  (``weather_forecast``); past-only covariates are not supported.

For iTransformer the future covariate of day ``d`` is the lead-1 forecast issued on day ``d-1`` during
training and the lead-``k`` forecast issued at the origin when predicting step ``k``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from foundation_models.models.base import BaseForecaster
from foundation_models.models.windows import forecast_variables

_LOSSES = {"mae": "MAE", "mse": "MSE", "huber": "HuberLoss"}


class NeuralForecaster(BaseForecaster):
    #: covariate groups the underlying neuralforecast model can use
    supported_groups: frozenset[str] = frozenset()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        unsupported = set(self.covariates) - set(self.supported_groups)
        if unsupported:
            raise ValueError(
                f"{self.name} (neuralforecast) does not support covariate groups {sorted(unsupported)}; "
                f"supported: {sorted(self.supported_groups) or 'none (univariate only)'}"
            )
        self.futr_vars: list[str] = []
        if "weather_forecast" in self.covariates:
            allowed = self.cfg.get("forecast_variables")  # optional subset to keep iTransformer small
            all_vars = forecast_variables(self.covariates["weather_forecast"])
            self.futr_vars = [v for v in all_vars if allowed is None or v in allowed]
        self.input_size = int(self.params.get("input_size", 120))
        self._nf = None

    # ------------------------------------------------------------------ to implement
    def _make_model(self, n_series: int) -> Any:
        raise NotImplementedError

    # ------------------------------------------------------------------ helpers
    def _loss(self) -> Any:
        import importlib

        losses = importlib.import_module("neuralforecast.losses.pytorch")
        return getattr(losses, _LOSSES[self.params.get("loss", "mae")])()

    def _common_kwargs(self) -> dict[str, Any]:
        p = self.params
        return {
            "h": self.horizon_max,
            "input_size": self.input_size,
            "max_steps": int(p.get("max_steps", 500)),
            "learning_rate": float(p.get("learning_rate", 1e-3)),
            "batch_size": int(p.get("batch_size", 32)),
            "scaler_type": p.get("scaler_type", "standard"),
            "loss": self._loss(),
            "random_seed": self.seed,
            # quiet, CPU/GPU auto-selected, nothing written to disk
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "enable_checkpointing": False,
            "logger": False,
        }

    def _futr_history(self, df: pd.DataFrame) -> pd.DataFrame:
        """Columns ``<var>`` = lead-1 forecast issued on the previous day (value 'for day d')."""
        out = {}
        by_station = df.groupby("unique_id", sort=False)
        for var in self.futr_vars:
            shifted = by_station[f"{var}_h1"].shift(1)
            out[var] = shifted.fillna(by_station[f"{var}_h1"].transform("first"))
        return pd.DataFrame(out, index=df.index)

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        base = df[["unique_id", "ds", "y"]]
        return pd.concat([base, self._futr_history(df)], axis=1) if self.futr_vars else base

    # ------------------------------------------------------------------ interface
    def fit(self, data: pd.DataFrame) -> NeuralForecaster:
        from neuralforecast import NeuralForecast

        frame = self._frame(data)
        n_series = frame["unique_id"].nunique()
        self._nf = NeuralForecast(models=[self._make_model(n_series)], freq="D")
        self._nf.fit(df=frame, val_size=0)
        return self

    def predict(self, history: pd.DataFrame, origins: pd.DataFrame) -> pd.DataFrame:
        if self._nf is None:
            raise RuntimeError("fit() must be called before predict()")
        history = history.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        frame = self._frame(history)
        model_col = type(self._nf.models[0]).__name__
        series = {uid: g for uid, g in frame.groupby("unique_id", sort=False)}
        raw = {uid: g for uid, g in history.groupby("unique_id", sort=False)}

        results: dict[tuple[str, pd.Timestamp], np.ndarray] = {}
        for cutoff, group in origins.groupby("cutoff", sort=True):
            hist_parts, futr_parts = [], []
            for uid, g in series.items():
                pos = int(g["ds"].searchsorted(cutoff, side="right"))
                hist_parts.append(g.iloc[max(0, pos - self.input_size) : pos])
                if self.futr_vars:
                    row = raw[uid].iloc[pos - 1]
                    futr = {"unique_id": uid, "ds": [cutoff + pd.Timedelta(days=k) for k in range(1, self.horizon_max + 1)]}
                    for var in self.futr_vars:
                        futr[var] = [row[f"{var}_h{k}"] for k in range(1, self.horizon_max + 1)]
                    futr_parts.append(pd.DataFrame(futr))
            hist = pd.concat(hist_parts, ignore_index=True)
            futr_df = pd.concat(futr_parts, ignore_index=True) if futr_parts else None
            out = self._nf.predict(df=hist, futr_df=futr_df).sort_values(["unique_id", "ds"])
            for uid in group["unique_id"]:
                results[(uid, cutoff)] = out.loc[out["unique_id"] == uid, model_col].to_numpy(float)

        values = np.stack([results[(uid, pd.Timestamp(c))] for uid, c in zip(origins["unique_id"], origins["cutoff"], strict=True)])
        return self.forecast_frame(origins, values)


class PatchTSTForecaster(NeuralForecaster):
    name = "patchtst"
    supported_groups = frozenset()

    def _make_model(self, n_series: int) -> Any:
        from neuralforecast.models import PatchTST

        p = self.params
        return PatchTST(
            **self._common_kwargs(),
            patch_len=int(p.get("patch_len", 16)),
            stride=int(p.get("stride", 8)),
            encoder_layers=int(p.get("encoder_layers", 3)),
            n_heads=int(p.get("n_heads", 4)),
            hidden_size=int(p.get("hidden_size", 64)),
            linear_hidden_size=int(p.get("linear_hidden_size", 128)),
            dropout=float(p.get("dropout", 0.2)),
        )


class ITransformerForecaster(NeuralForecaster):
    name = "itransformer"
    supported_groups = frozenset({"weather_forecast"})

    def _make_model(self, n_series: int) -> Any:
        from neuralforecast.models import iTransformer

        p = self.params
        return iTransformer(
            **self._common_kwargs(),
            n_series=n_series,
            futr_exog_list=self.futr_vars or None,
            hidden_size=int(p.get("hidden_size", 128)),
            n_heads=int(p.get("n_heads", 4)),
            e_layers=int(p.get("e_layers", 2)),
            d_ff=int(p.get("d_ff", 256)),
            dropout=float(p.get("dropout", 0.1)),
        )
