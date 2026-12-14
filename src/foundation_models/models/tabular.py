"""Classical ML: Ridge regression and LightGBM with a direct multi-horizon strategy.

One regressor per forecast horizon ``h`` predicts ``y_{t+h}`` (or the change ``y_{t+h} - y_t``,
``target_transform: diff``, the default) from features built at the forecast origin ``t``.
``scope: per_station`` trains separate models per station (as in the original study),
``scope: global`` pools all stations.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import RegressorMixin
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from foundation_models.features import build_features, horizon_targets
from foundation_models.models.base import BaseForecaster
from foundation_models.parallel import n_jobs


def _fit_one(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    """Fit one (station, horizon) pipeline; module-level so joblib can ship it to any backend."""
    return pipe.fit(X, y)


class TabularForecaster(BaseForecaster):
    """Shared direct-strategy machinery; subclasses only define the estimator."""

    engineered_features = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.scope: str = self.cfg.get("scope", "per_station")
        self.transform: str = self.cfg.get("target_transform", "diff")
        self.feature_spec: dict[str, Any] = self.cfg.get("features", {})
        self.select_k: int | None = self.params.get("select_k")
        # engineered columns accepted by Boruta (feature_selection.py); None = use every feature
        self.selected_features: list[str] | None = self.cfg.get("selected_features")
        self._models: dict[str, list[Pipeline]] = {}

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = build_features(df, self.covariates, self.feature_spec)
        return X[self.selected_features] if self.selected_features else X

    @abstractmethod
    def make_regressor(self) -> RegressorMixin: ...

    def _pipeline(self) -> Pipeline:
        steps: list[tuple[str, Any]] = [("scale", StandardScaler())]
        if self.select_k:
            steps.append(("select", SelectKBest(f_regression, k=self.select_k)))
        steps.append(("model", self.make_regressor()))
        return Pipeline(steps)

    def _groups(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Row masks of the training groups: one per station, or a single pooled group."""
        if self.scope == "global":
            return {"__global__": np.ones(len(df), dtype=bool)}
        return {uid: (df["unique_id"] == uid).to_numpy() for uid in df["unique_id"].unique()}

    def fit(self, data: pd.DataFrame, val_size: int = 0) -> TabularForecaster:
        data = data.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        X = self._features(data)
        targets = horizon_targets(data, self.horizon_max, self.transform)
        self._models = {}
        groups = self._groups(data)
        k_all = bool(self.select_k and self.select_k > X.shape[1])

        def jobs():  # lazily, so only the fits in flight hold their row subsets
            for mask in groups.values():
                for h in range(1, self.horizon_max + 1):
                    y = targets[f"target_h{h}"].to_numpy()
                    # the last h rows of each station have no target yet; gap-filled target days are NaN too
                    ok = mask & ~np.isnan(y)
                    pipe = self._pipeline()
                    if k_all:
                        pipe.set_params(select__k="all")
                    yield delayed(_fit_one)(pipe, X[ok], y[ok])

        # The fits are independent and tiny, so run them side by side with one thread each (threads: LightGBM and
        # numpy release the GIL). Capping the inner libraries at 1 thread, whatever the worker count, makes the
        # result identical for every ``FM_N_JOBS``.
        with threadpool_limits(limits=1):
            fitted = Parallel(n_jobs=n_jobs(), prefer="threads")(jobs())
        for i, key in enumerate(groups):
            self._models[key] = fitted[i * self.horizon_max : (i + 1) * self.horizon_max]
        return self

    def predict(self, history: pd.DataFrame, origins: pd.DataFrame) -> pd.DataFrame:
        history = history.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        X = self._features(history)
        keys = pd.MultiIndex.from_frame(history[["unique_id", "ds"]])
        pos = keys.get_indexer(pd.MultiIndex.from_arrays([origins["unique_id"], origins["cutoff"]]))
        if (pos < 0).any():
            raise ValueError("Some forecast origins are not present in the history frame.")
        X_orig = X.iloc[pos]
        y_now = history["y"].to_numpy()[pos]

        out = np.empty((len(origins), self.horizon_max))
        for uid in origins["unique_id"].unique():
            rows = (origins["unique_id"] == uid).to_numpy()
            models = self._models["__global__" if self.scope == "global" else uid]
            for h, pipe in enumerate(models):
                pred = pipe.predict(X_orig[rows])
                out[rows, h] = y_now[rows] + pred if self.transform == "diff" else pred
        return self.forecast_frame(origins, out)


class RidgeForecaster(TabularForecaster):
    name = "ridge"

    def make_regressor(self) -> RegressorMixin:
        return Ridge(alpha=float(self.params.get("alpha", 1.0)))


class LightGBMForecaster(TabularForecaster):
    name = "lightgbm"

    def make_regressor(self) -> RegressorMixin:
        from lightgbm import LGBMRegressor

        p = self.params
        return LGBMRegressor(
            n_estimators=int(p.get("n_estimators", 400)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            num_leaves=int(p.get("num_leaves", 15)),
            min_child_samples=int(p.get("min_child_samples", 20)),
            subsample=float(p.get("subsample", 0.8)),
            subsample_freq=int(p.get("subsample_freq", 1)),  # 0 would silently disable `subsample`
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            reg_alpha=float(p.get("reg_alpha", 0.0)),
            min_split_gain=float(p.get("min_split_gain", 0.0)),
            max_depth=int(p.get("max_depth", -1)),  # tree size is controlled by num_leaves
            n_jobs=int(p.get("n_jobs", 1)),  # the (station, horizon) fits run in parallel instead (FM_N_JOBS)
            random_state=self.seed,
            verbose=-1,
        )
