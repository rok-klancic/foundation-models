"""Synthetic data shared by the tests (no data files or model downloads needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

HORIZON = 5
FC_VARS = ["fc_tn", "fc_tx"]
WEATHER = ["precipitation", "temperature_avg"]


def make_frame(n_days: int = 700, stations: tuple[str, ...] = ("a", "b"), seed: int = 0) -> pd.DataFrame:
    """Random-walk target with a seasonal component, weather columns and forecast columns."""
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2015-01-01", periods=n_days, freq="D")
    parts = []
    for i, uid in enumerate(stations):
        season = np.sin(2 * np.pi * np.arange(n_days) / 365.25)
        temp = 10 + 8 * season + rng.normal(0, 1, n_days)
        y = 100 + i + np.cumsum(rng.normal(0, 0.1, n_days)) + 0.5 * season
        df = pd.DataFrame(
            {
                "unique_id": uid,
                "ds": ds,
                "y": y,
                "precipitation": rng.gamma(1.0, 2.0, n_days),
                "temperature_avg": temp,
            }
        )
        for var in FC_VARS:
            for h in range(HORIZON + 1):
                df[f"{var}_h{h}"] = temp + rng.normal(0, 1, n_days)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def frame() -> pd.DataFrame:
    return make_frame()


@pytest.fixture
def cfg() -> dict:
    return {
        "seed": 0,
        "horizon_max": HORIZON,
        "split": {"val_len": 60, "test_len": 90, "origin_stride": 1},
        "metrics": ["r2", "mae", "rmse"],
        "tuning": {"enabled": False, "n_trials": 2},
    }


@pytest.fixture
def covariates(frame) -> dict[str, list[str]]:
    return {
        "weather_obs": list(WEATHER),
        "weather_forecast": [c for c in frame.columns if c.startswith("fc_")],
    }
