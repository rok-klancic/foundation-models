"""Forecast lead of past days: date-hashed lead, lagged lead forecasts, window builder."""

import numpy as np
import pandas as pd
import pytest

from foundation_models.models.windows import (
    WindowBuilder,
    hashed_lead,
    lagged_lead_forecasts,
    parse_context_length,
    resolve_leads,
)

H = 5


def _lead_frame(n_days: int = 40) -> pd.DataFrame:
    """Two stations; ``fc_x_h<k>`` = 1000*k + day index (+100000 for station b), so every value names its origin."""
    ds = pd.date_range("2020-01-01", periods=n_days, freq="D")
    parts = []
    for i, uid in enumerate(("a", "b")):
        df = pd.DataFrame({"unique_id": uid, "ds": ds, "y": np.arange(n_days, dtype=float)})
        for k in range(H + 1):
            df[f"fc_x_h{k}"] = 1000.0 * k + np.arange(n_days) + 100_000 * i
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def test_hashed_lead_is_a_deterministic_function_of_the_date():
    ds = pd.date_range("2018-01-01", "2020-12-31", freq="D")
    lead = hashed_lead(ds, H)
    assert set(lead) == {1, 2, 3, 4, 5}
    assert (np.bincount(lead)[1:] / len(ds)).min() > 0.15  # roughly uniform
    np.testing.assert_array_equal(lead, hashed_lead(ds, H))
    # same date -> same lead, whatever else is in the frame, in any order, as Series or index
    pick = [10, 500, 900]
    np.testing.assert_array_equal(hashed_lead(pd.Series(ds[pick][::-1]), H), lead[pick][::-1])


def test_resolve_leads():
    ds = pd.date_range("2020-01-01", periods=4)
    np.testing.assert_array_equal(resolve_leads(ds, 3, H), [3, 3, 3, 3])
    np.testing.assert_array_equal(resolve_leads(ds, 0, H), [0, 0, 0, 0])
    np.testing.assert_array_equal(resolve_leads(ds, "random", H), hashed_lead(ds, H))
    for bad in (6, -1, "foo"):
        with pytest.raises(ValueError):
            resolve_leads(ds, bad, H)


def test_lagged_lead_forecasts_use_the_issue_day_of_the_lead():
    df = _lead_frame()
    leads = hashed_lead(df["ds"], H)
    out = lagged_lead_forecasts(df, ["fc_x"], leads)["fc_x"].to_numpy()
    day = np.tile(np.arange(40), 2)
    station = np.repeat([0, 100_000], 40)
    # the forecast for day d issued L days earlier: lead-L column of row d-L; before that, the same-day lead-0 value
    expected = np.where(day >= leads, 1000.0 * leads + (day - leads) + station, day + station)
    np.testing.assert_array_equal(out, expected)
    assert (day >= leads).sum() > 0 and (day < leads).sum() > 0  # both branches exercised


@pytest.mark.parametrize("lead", [0, 1, 4])
def test_constant_lead(lead):
    df = _lead_frame()
    out = lagged_lead_forecasts(df, ["fc_x"], resolve_leads(df["ds"], lead, H))["fc_x"].to_numpy()
    day = np.tile(np.arange(40), 2)
    station = np.repeat([0, 100_000], 40)
    expected = np.where(day >= lead, 1000.0 * lead + (day - lead) + station, day + station)
    np.testing.assert_array_equal(out, expected)


def _builder(df, history_lead):
    cols = {"weather_forecast": [c for c in df.columns if c.startswith("fc_")]}
    return WindowBuilder(df, cols, H, context_length=20, history_lead=history_lead)


def test_window_builder_past_forecasts():
    df = _lead_frame()
    cutoff = df["ds"].iloc[30]
    w0 = _builder(df, 0).get("a", cutoff)
    np.testing.assert_array_equal(w0.fc_past[:, 0], 1.0 * np.arange(11, 31))  # old behaviour: same-day forecast
    w = _builder(df, "random").get("a", cutoff)
    leads = hashed_lead(w.ds, H)
    np.testing.assert_array_equal(w.fc_past[:, 0], 1000.0 * leads + (np.arange(11, 31) - leads))
    # the horizon: lead k issued on the origin day
    np.testing.assert_array_equal(w.fc_future[:, 0], [1000.0 * k + 30 for k in range(1, H + 1)])


def test_parse_context_length():
    assert parse_context_length("all_available") is None and parse_context_length(None) is None
    assert parse_context_length(365) == 365 and parse_context_length("180") == 180
    for bad in ("foo", 0, -5):
        with pytest.raises(ValueError, match="context_length"):
            parse_context_length(bad)


def test_window_builder_all_available_uses_the_whole_history():
    df = _lead_frame()
    cols = {"weather_forecast": [c for c in df.columns if c.startswith("fc_")]}
    builder = WindowBuilder(df, cols, H, context_length=parse_context_length("all_available"), history_lead=1)
    for pos in (0, 7, 30):
        w = builder.get("a", df["ds"].iloc[pos])
        np.testing.assert_array_equal(w.y, np.arange(pos + 1, dtype=float))
    # a fixed length longer than the history gives the same window
    long = WindowBuilder(df, cols, H, context_length=365, history_lead=1).get("a", df["ds"].iloc[30])
    np.testing.assert_array_equal(long.y, builder.get("a", df["ds"].iloc[30]).y)


def test_window_builder_ignores_everything_after_the_origin():
    df = _lead_frame()
    cutoff = df["ds"].iloc[30]
    before = _builder(df, "random").get("a", cutoff)
    tampered = df.copy()
    tampered.loc[tampered["ds"] > cutoff, [c for c in df.columns if c not in ("unique_id", "ds")]] = 12345.0
    after = _builder(tampered, "random").get("a", cutoff)
    np.testing.assert_array_equal(before.fc_past, after.fc_past)
    np.testing.assert_array_equal(before.fc_future, after.fc_future)
