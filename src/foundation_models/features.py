"""Run-time feature engineering for the tabular models (LightGBM, Ridge).

Replaces the old pre-baked ``shift`` / ``average`` / ``diff`` columns (a 2.7 GB file) with
vectorised, config-driven features. **Every feature at row t only depends on rows <= t** (plus the
weather forecasts issued on day t), so it is safe to compute on a frame that also contains the
future; the forecasting protocol relies on this.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_SPEC: dict[str, Any] = {
    "target_diffs": list(range(1, 11)),  # y_t - y_{t-k}
    "weather_lags": list(range(1, 11)),  # weather_{t-k}
    "weather_windows": list(range(2, 11)),  # rolling mean over the last w days
    "calendar": True,  # sin/cos day-of-year, month
}


def build_features(
    df: pd.DataFrame, covariates: dict[str, list[str]], spec: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Feature matrix aligned with ``df`` (same index). ``df`` must be sorted by (unique_id, ds)."""
    spec = {**DEFAULT_SPEC, **(spec or {})}
    obs = covariates.get("weather_obs", [])
    forecast = covariates.get("weather_forecast", [])
    by_station = df.groupby("unique_id", sort=False)

    cols: dict[str, pd.Series | np.ndarray] = {"y_level": df["y"]}

    for k in spec["target_diffs"]:
        lagged = by_station["y"].shift(k)
        lagged = lagged.fillna(by_station["y"].transform("first"))
        cols[f"y_diff{k}"] = df["y"] - lagged

    for col in obs:
        cols[col] = df[col]
        first = by_station[col].transform("first")
        for k in spec["weather_lags"]:
            cols[f"{col}_lag{k}"] = by_station[col].shift(k).fillna(first)
        for w in spec["weather_windows"]:
            cols[f"{col}_ma{w}"] = by_station[col].transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())

    for col in forecast:
        cols[col] = df[col]

    if spec["calendar"]:
        doy = df["ds"].dt.day_of_year.to_numpy()
        cols["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        cols["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        cols["month"] = df["ds"].dt.month.to_numpy()

    return pd.DataFrame(cols, index=df.index)


def horizon_targets(df: pd.DataFrame, horizon_max: int, transform: str = "diff") -> pd.DataFrame:
    """Direct-forecast targets ``target_h{h}`` = y_{t+h} (or y_{t+h} - y_t), NaN where unavailable.

    If ``df`` has a ``y_observed`` column, a target whose day ``t+h`` was gap-filled is NaN as well: a
    carried-forward value is not a measurement, so it is not a label (evaluation skips these days too).
    Only the target day is masked, not the origin ``t``: an example that starts from a stale filled
    value looks exactly like inference at a filled origin.
    """
    by_station = df.groupby("unique_id", sort=False)["y"]
    observed = df["y_observed"].astype(bool).groupby(df["unique_id"], sort=False) if "y_observed" in df.columns else None
    out = {}
    for h in range(1, horizon_max + 1):
        future = by_station.shift(-h)
        target = future - df["y"] if transform == "diff" else future
        if observed is not None:
            target = target.where(observed.shift(-h, fill_value=True))
        out[f"target_h{h}"] = target
    return pd.DataFrame(out, index=df.index)
