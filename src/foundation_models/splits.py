"""Chronological train / validation / test protocol with rolling forecast origins.

Per station the series is cut by length: the last ``test_len`` days are the test window, the
``val_len`` days before them the validation window, everything earlier is training data.

A *forecast origin* ``t`` is a day at the end of which the model issues forecasts for days
``t+1 .. t+H``. It may use the target and observed weather up to and including ``t`` and the
weather forecasts issued on day ``t``. Evaluation windows are defined on *target* dates:
a prediction for day ``d = t + h`` counts toward a window if ``d`` lies inside it, so each
horizon is scored on exactly the same target days (``test_len`` of them).

``split.origin_stride`` thins the test origins; ``split.val_origin_stride`` (default: the same) thins the
validation origins, which only score tuning trials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Window:
    """Inclusive range of target dates."""

    start: pd.Timestamp
    end: pd.Timestamp


@dataclass
class Protocol:
    horizon_max: int
    train: pd.DataFrame  # rows before the validation window (used for fitting / tuning)
    train_val: pd.DataFrame  # rows before the test window (used for the final refit)
    val_origins: pd.DataFrame  # columns unique_id, cutoff
    test_origins: pd.DataFrame
    val_windows: dict[str, Window]
    test_windows: dict[str, Window]


def make_origins(
    dates: pd.DatetimeIndex, window: Window, horizon_max: int, stride: int = 1
) -> list[pd.Timestamp]:
    """Origins whose forecasts (t+1..t+H) cover the target dates of ``window``."""
    first_pos = max(dates.searchsorted(window.start) - horizon_max, 0)
    last_pos = dates.searchsorted(window.end, side="right") - 2  # origin one day before last target
    positions = range(first_pos, last_pos + 1, stride)
    return [dates[p] for p in positions]


def build_protocol(df: pd.DataFrame, cfg: dict[str, Any]) -> Protocol:
    """Cut every station of a long frame according to ``cfg['split']`` and ``cfg['horizon_max']``."""
    val_len, test_len = cfg["split"]["val_len"], cfg["split"]["test_len"]
    stride = cfg["split"].get("origin_stride", 1)
    val_stride = cfg["split"].get("val_origin_stride") or stride
    horizon_max = cfg["horizon_max"]

    train_parts, train_val_parts = [], []
    val_origins, test_origins = [], []
    val_windows: dict[str, Window] = {}
    test_windows: dict[str, Window] = {}

    for uid, g in df.groupby("unique_id", sort=True):
        g = g.sort_values("ds")
        n = len(g)
        if n <= val_len + test_len + horizon_max:
            raise ValueError(f"Station {uid} has only {n} rows; not enough for the configured split.")
        dates = pd.DatetimeIndex(g["ds"])
        val_w = Window(dates[n - test_len - val_len], dates[n - test_len - 1])
        test_w = Window(dates[n - test_len], dates[n - 1])

        train_parts.append(g.iloc[: n - test_len - val_len])
        train_val_parts.append(g.iloc[: n - test_len])
        val_windows[uid], test_windows[uid] = val_w, test_w
        for store, w, s in ((val_origins, val_w, val_stride), (test_origins, test_w, stride)):
            store.extend((uid, t) for t in make_origins(dates, w, horizon_max, s))

    def origins_frame(rows: list[tuple[str, pd.Timestamp]]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=["unique_id", "cutoff"])

    return Protocol(
        horizon_max=horizon_max,
        train=pd.concat(train_parts, ignore_index=True),
        train_val=pd.concat(train_val_parts, ignore_index=True),
        val_origins=origins_frame(val_origins),
        test_origins=origins_frame(test_origins),
        val_windows=val_windows,
        test_windows=test_windows,
    )


def holdout_origins(
    data: pd.DataFrame, val_size: int, horizon_max: int, stride: int = 1
) -> tuple[pd.DataFrame, dict[str, Window]]:
    """Origins and target windows of the last ``val_size`` rows of every series in ``data``.

    This is the validation window of :func:`build_protocol` seen from ``train_val``: a model that gets
    ``fit(train_val, val_size=val_len)`` holds these rows out and early-stops on the forecasts over them.
    """
    rows: list[tuple[str, pd.Timestamp]] = []
    windows: dict[str, Window] = {}
    for uid, g in data.groupby("unique_id", sort=True):
        dates = pd.DatetimeIndex(g.sort_values("ds")["ds"])
        n = len(dates)
        if n <= val_size + horizon_max:
            raise ValueError(f"Station {uid} has only {n} rows; not enough for val_size={val_size}.")
        windows[uid] = Window(dates[n - val_size], dates[n - 1])
        rows.extend((uid, t) for t in make_origins(dates, windows[uid], horizon_max, stride))
    return pd.DataFrame(rows, columns=["unique_id", "cutoff"]), windows


def restrict_to_windows(preds: pd.DataFrame, windows: dict[str, Window]) -> pd.DataFrame:
    """Keep only predictions whose target date ``ds`` falls inside the station's window."""
    start = preds["unique_id"].map({k: w.start for k, w in windows.items()})
    end = preds["unique_id"].map({k: w.end for k, w in windows.items()})
    return preds[(preds["ds"] >= start) & (preds["ds"] <= end)]
