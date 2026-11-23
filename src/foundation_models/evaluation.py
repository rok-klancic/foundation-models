"""Metrics on the common prediction frame.

Every model returns a long frame with columns ``unique_id, cutoff, h, ds, y_hat``. This module
attaches the observed target and scores it, so all models are compared with identical code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PREDICTION_COLUMNS = ["unique_id", "cutoff", "h", "ds", "y_hat"]


def attach_truth(preds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Add the observed target ``y`` for each prediction's target date.

    If ``df`` has a ``y_observed`` column, target days that were gap-filled (not measured) are dropped,
    so only real measurements are scored. The mask depends on the target date only, so every horizon
    of a station is still scored on the same days.
    """
    missing = [c for c in PREDICTION_COLUMNS if c not in preds.columns]
    if missing:
        raise ValueError(f"Prediction frame is missing columns {missing}")
    columns = ["unique_id", "ds", "y"] + (["y_observed"] if "y_observed" in df.columns else [])
    out = preds.merge(df[columns], on=["unique_id", "ds"], how="inner")
    if "y_observed" in out.columns:
        out = out[out["y_observed"].astype(bool)].drop(columns="y_observed")
    return out.reset_index(drop=True)


def r2(y: np.ndarray, y_hat: np.ndarray) -> float:
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot


def mae(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - y_hat)))


def rmse(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


METRICS = {"r2": r2, "mae": mae, "rmse": rmse}


def score(scored: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Per (station, horizon) metrics. ``scored`` must contain ``y`` and ``y_hat``."""
    rows = []
    for (uid, h), g in scored.groupby(["unique_id", "h"], sort=True):
        y, y_hat = g["y"].to_numpy(float), g["y_hat"].to_numpy(float)
        rows.append({"unique_id": uid, "h": h, "n": len(g), **{m: METRICS[m](y, y_hat) for m in metrics}})
    return pd.DataFrame(rows)


def summarize(per_station: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Average the per-station metrics over stations for each horizon (+ an ``all`` row)."""
    by_h = per_station.groupby("h")[metrics].mean().reset_index()
    overall = pd.DataFrame([{"h": "all", **per_station[metrics].mean().to_dict()}])
    return pd.concat([by_h.astype({"h": object}), overall], ignore_index=True)
