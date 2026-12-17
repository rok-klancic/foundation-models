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
from foundation_models.models.windows import (
    WindowBuilder,
    forecast_variables,
    lagged_lead_forecasts,
    parse_context_length,
    resolve_leads,
)

# LoRA target modules: the ones Chronos-2's own default LoRA config adapts (attention projections + output head).
# The config's ``lora:`` section (r, lora_alpha, ...) is merged over this.
LORA_DEFAULTS = {
    "r": 8,
    "lora_alpha": 16,
    "target_modules": [
        "self_attention.q",
        "self_attention.v",
        "self_attention.k",
        "self_attention.o",
        "output_patch_embedding.output_layer",
    ],
}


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


class Chronos2FineTunedForecaster(Chronos2Forecaster):
    """Chronos-2 fine-tuned on the training windows of all stations (one global model), LoRA or full.

    ``fit(data, val_size=n)`` holds out the last ``n`` rows of every series, trains on the rest and, every
    ``val_check_steps`` steps, forecasts the held-out validation origins with the model being trained. The mean
    MAE of those forecasts (the metric of the reports) decides the best weights, which are put back when training
    ends: after ``early_stop_patience_steps`` checks without improvement, or at ``max_steps_cap``. Step 0 is the
    zero-shot model, so the run never ends up worse on validation than zero-shot. The early-stopped model is used
    as is (no refit on train + validation, see ``refit_after_early_stop``). ``fit(data)`` without ``val_size``
    trains for exactly ``max_steps`` steps.

    Training windows are sampled by Chronos itself from the whole series; known-future covariates take their
    values from the same lagged-lead forecast series as the context of ``predict`` (``history_lead``).
    ``predict`` is inherited and runs on the fine-tuned weights.
    """

    name = "chronos2_ft"
    early_stopping = True
    refit_after_early_stop = False  # runner: use the early-stopped model directly

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.best_step: int | None = None
        self.stopped_step: int | None = None
        self.best_val_mae: float | None = None
        self.zero_shot_val_mae: float | None = None
        self.val_curve: list[tuple[int, float]] = []
        self.train_loss: list[tuple[int, float]] = []
        self.log_dir = None  # set by the runner: train_loss.csv / val_curve.csv are appended to there during fit

    # ------------------------------------------------------------------ training data
    def _training_inputs(self, train: pd.DataFrame) -> list[dict]:
        obs_cols = list(self.covariates.get("weather_obs", []))
        fc_vars = forecast_variables(self.covariates.get("weather_forecast", []))
        history_lead = self.cfg.get("history_lead", "random")
        inputs: list[dict] = []
        for _, g in train.sort_values(["unique_id", "ds"]).groupby("unique_id", sort=False):
            g = g.reset_index(drop=True)
            item: dict = {"target": g["y"].to_numpy(np.float32)}
            if obs_cols or fc_vars:
                past = {c: g[c].to_numpy(np.float32) for c in obs_cols}
                if fc_vars:
                    lagged = lagged_lead_forecasts(g, fc_vars, resolve_leads(g["ds"], history_lead, self.horizon_max))
                    past.update({v: lagged[v].to_numpy(np.float32) for v in fc_vars})
                    item["future_covariates"] = {v: None for v in fc_vars}  # known in the future, values from the past series
                item["past_covariates"] = past
            inputs.append(item)
        return inputs

    def _validation_mae(self, model, data: pd.DataFrame, origins: pd.DataFrame, windows: dict) -> float:
        """Mean MAE over stations and horizons of ``model``'s forecasts of the validation origins."""
        import torch
        from chronos import Chronos2Pipeline

        from foundation_models.evaluation import attach_truth, score
        from foundation_models.splits import restrict_to_windows

        was_training = model.training
        model.eval()
        self._pipeline = Chronos2Pipeline(model=model)  # shares the weights being trained
        try:
            with torch.no_grad():
                preds = self.predict(data, origins)
        finally:
            model.train(was_training)
        scored = attach_truth(restrict_to_windows(preds, windows), data)
        return float(score(scored, ["mae"])["mae"].mean())

    # ------------------------------------------------------------------ interface
    def fit(self, data: pd.DataFrame, val_size: int = 0) -> Chronos2FineTunedForecaster:
        import tempfile

        from chronos import Chronos2Pipeline

        from foundation_models.models.hf_callbacks import ValOriginEarlyStopping
        from foundation_models.splits import holdout_origins

        p = self.params
        mode = str(p.get("finetune_mode", "lora"))
        if mode not in ("lora", "full"):
            raise ValueError(f"finetune_mode must be 'lora' or 'full', got {mode!r}")
        data = data.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        rows_from_end = data.groupby("unique_id", sort=False).cumcount(ascending=False)
        train = data[rows_from_end >= int(val_size)]

        base = self.pipeline  # pretrained weights (fit trains a copy)
        context_length = parse_context_length(p.get("context_length", "all_available"))
        train_context = context_length or base.model_context_length  # None = the whole history, up to the model's limit

        callbacks = []
        early = None
        if val_size > 0:
            origins, windows = holdout_origins(data, val_size, self.horizon_max, int(p.get("val_origin_stride", 7)))
            early = ValOriginEarlyStopping(
                lambda model: self._validation_mae(model, data, origins, windows),
                every=int(p.get("val_check_steps", 100)),
                patience=int(p.get("early_stop_patience_steps", 5)),
                name=self.cfg.get("name", self.name),
                log_dir=self.log_dir,
                print_every=int(p.get("print_loss_steps", 10)),
            )
            callbacks.append(early)
            num_steps = int(p.get("max_steps_cap", 2000))
        else:
            num_steps = int(p.get("max_steps", 500))

        lora_config = {**LORA_DEFAULTS, **(p.get("lora") or {})} if mode == "lora" else None
        with tempfile.TemporaryDirectory(prefix="chronos2_ft_") as out_dir:
            tuned = base.fit(
                self._training_inputs(train),
                prediction_length=self.horizon_max,
                finetune_mode=mode,
                lora_config=lora_config,
                context_length=train_context,
                learning_rate=float(p.get("learning_rate", 1e-5 if mode == "lora" else 1e-6)),
                num_steps=num_steps,
                batch_size=int(p.get("train_batch_size", 32)),
                output_dir=out_dir,
                callbacks=callbacks,
                remove_printer_callback=True,
                disable_tqdm=True,
                logging_steps=int(p.get("log_steps", 1)),  # Chronos' default is 100; goes to TrainingArguments
                seed=self.seed,
            )
        if mode == "lora" and hasattr(tuned.model, "merge_and_unload"):
            tuned = Chronos2Pipeline(model=tuned.model.merge_and_unload())  # plain weights, no adapter overhead
        self._pipeline = tuned

        if early is not None:
            self.best_step, self.stopped_step = early.best_step, early.last_step
            self.best_val_mae, self.zero_shot_val_mae = early.best_mae, early.zero_shot_mae
            self.val_curve, self.train_loss = early.curve, early.train_loss
        return self

    def get_params(self) -> dict:
        params = super().get_params()
        for key in ("best_step", "stopped_step", "best_val_mae", "zero_shot_val_mae"):
            if getattr(self, key) is not None:
                params[key] = getattr(self, key)
        if self.val_curve:
            params["val_curve"] = [[s, m] for s, m in self.val_curve]
            params["train_loss"] = [[s, v] for s, v in self.train_loss]
        return params
