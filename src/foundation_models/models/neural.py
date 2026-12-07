"""Deep learning models via neuralforecast: N-HiTS and TFT.

Both are trained once, globally, on all stations (``fit``) and then applied to every forecast
origin without refitting. Prediction runs once per origin *date* over all stations together.

Both neuralforecast implementations are univariate (one target series per station, shared weights)
and accept historic and known-future exogenous variables, so the two covariate groups map as:

* ``weather_obs``       -> ``hist_exog_list``  (observed weather, known up to the origin only)
* ``weather_forecast``  -> ``futr_exog_list``  (weather forecasts, known for the whole horizon)

For a forecast variable the future covariate of a past day ``d`` (training, and the input window when
predicting) is the forecast for ``d`` issued ``L`` days earlier, known at ``d-L`` so no leakage. ``L`` is a
hash of the date in ``1..horizon_max`` (config ``history_lead: random``), so training sees the same mix of
forecast noise as the horizon; a constant ``history_lead`` (e.g. ``1``) gives the old behaviour. When
predicting step ``k`` the covariate is the lead-``k`` forecast issued at the origin.

With ``lead_feature`` (default on) one more future covariate ``fc_lead`` carries the lead of these values
(the hashed ``L`` on past days, ``k`` at step ``k``), so the model can learn how far to trust a forecast.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from foundation_models.models.base import BaseForecaster
from foundation_models.models.windows import forecast_variables, lagged_lead_forecasts, resolve_leads

_LOSSES = {"mae": "MAE", "mse": "MSE", "huber": "HuberLoss"}
LEAD_FEATURE = "fc_lead"


class NeuralForecaster(BaseForecaster):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.hist_vars: list[str] = list(self.covariates.get("weather_obs", []))
        self.futr_vars: list[str] = []
        if "weather_forecast" in self.covariates:
            allowed = self.cfg.get("forecast_variables")  # optional subset of forecast variables
            all_vars = forecast_variables(self.covariates["weather_forecast"])
            self.futr_vars = [v for v in all_vars if allowed is None or v in allowed]
        self.history_lead: int | str = self.cfg.get("history_lead", "random")
        want_lead_feature = bool(self.cfg.get("lead_feature", True))
        if want_lead_feature and self.futr_vars and self.history_lead != "random":
            raise ValueError(
                f"lead_feature needs history_lead='random' (got {self.history_lead!r}): a constant lead in training "
                "would be out of distribution at test time. Set lead_feature=false to use a constant history_lead."
            )
        self.lead_feature = want_lead_feature and bool(self.futr_vars)
        self.input_size = int(self.params.get("input_size", 120))
        self._nf = None

    # ------------------------------------------------------------------ to implement
    def _make_model(self) -> Any:
        raise NotImplementedError

    # ------------------------------------------------------------------ helpers
    def _loss(self) -> Any:
        import importlib

        losses = importlib.import_module("neuralforecast.losses.pytorch")
        return getattr(losses, _LOSSES[self.params.get("loss", "mae")])()

    def _common_kwargs(self) -> dict[str, Any]:
        p = self.params
        kwargs = {
            "h": self.horizon_max,
            "input_size": self.input_size,
            "hist_exog_list": self.hist_vars or None,
            "futr_exog_list": (self.futr_vars + ([LEAD_FEATURE] if self.lead_feature else [])) or None,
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
        if p.get("windows_batch_size") is not None:  # else the neuralforecast default (1024 windows)
            kwargs["windows_batch_size"] = int(p["windows_batch_size"])
        return kwargs

    def _futr_history(self, df: pd.DataFrame) -> pd.DataFrame:
        """Columns ``<var>`` = the forecast for day ``d`` issued ``L_d`` days earlier, plus ``fc_lead`` = ``L_d``."""
        leads = resolve_leads(df["ds"], self.history_lead, self.horizon_max)
        out = lagged_lead_forecasts(df, self.futr_vars, leads)
        if self.lead_feature:
            out[LEAD_FEATURE] = leads.astype(float)
        return out

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        parts = [df[["unique_id", "ds", "y"]]]
        if self.hist_vars:
            parts.append(df[self.hist_vars])
        if self.futr_vars:
            parts.append(self._futr_history(df))
        return pd.concat(parts, axis=1)

    # ------------------------------------------------------------------ interface
    def fit(self, data: pd.DataFrame) -> NeuralForecaster:
        from neuralforecast import NeuralForecast

        frame = self._frame(data)
        self._nf = NeuralForecast(models=[self._make_model()], freq="D")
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
                    if self.lead_feature:
                        futr[LEAD_FEATURE] = [float(k) for k in range(1, self.horizon_max + 1)]
                    futr_parts.append(pd.DataFrame(futr))
            hist = pd.concat(hist_parts, ignore_index=True)
            futr_df = pd.concat(futr_parts, ignore_index=True) if futr_parts else None
            out = self._nf.predict(df=hist, futr_df=futr_df).sort_values(["unique_id", "ds"])
            for uid in group["unique_id"]:
                results[(uid, cutoff)] = out.loc[out["unique_id"] == uid, model_col].to_numpy(float)

        values = np.stack([results[(uid, pd.Timestamp(c))] for uid, c in zip(origins["unique_id"], origins["cutoff"], strict=True)])
        return self.forecast_frame(origins, values)


class NHITSForecaster(NeuralForecaster):
    name = "nhits"

    def _make_model(self) -> Any:
        from neuralforecast.models import NHITS

        p = self.params
        n_blocks = [int(b) for b in p.get("n_blocks", [1, 1, 1])]
        n_stacks = len(n_blocks)
        width = int(p.get("mlp_width", 512))
        return NHITS(
            **self._common_kwargs(),
            stack_types=n_stacks * ["identity"],
            n_blocks=n_blocks,
            mlp_units=n_stacks * [[width, width]],
            n_pool_kernel_size=[int(k) for k in p.get("n_pool_kernel_size", [2, 2, 1])],
            n_freq_downsample=[int(k) for k in p.get("n_freq_downsample", [4, 2, 1])],
            pooling_mode=p.get("pooling_mode", "MaxPool1d"),
            interpolation_mode=p.get("interpolation_mode", "linear"),
            dropout_prob_theta=float(p.get("dropout_prob_theta", 0.0)),
            activation=p.get("activation", "ReLU"),
        )


class TFTForecaster(NeuralForecaster):
    name = "tft"

    def _make_model(self) -> Any:
        from neuralforecast.models import TFT

        p = self.params
        return TFT(
            **self._common_kwargs(),
            hidden_size=int(p.get("hidden_size", 64)),
            n_head=int(p.get("n_head", 4)),
            attn_dropout=float(p.get("attn_dropout", 0.0)),
            dropout=float(p.get("dropout", 0.1)),
            n_rnn_layers=int(p.get("n_rnn_layers", 1)),
            rnn_type=p.get("rnn_type", "lstm"),
            grn_activation=p.get("grn_activation", "ELU"),
        )
