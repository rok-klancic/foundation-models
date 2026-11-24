"""Data-pipeline tests on synthetic inputs (no database, no network)."""

import numpy as np
import pandas as pd
import pytest

from foundation_models.data.forecasts import _fill_from_previous_issue
from foundation_models.data.stations import (
    build_mapping,
    clean_target_series,
    fill_gaps,
    longest_gap,
    pick_candidate,
    resolve_coordinates,
    validate_mapping,
)
from foundation_models.data.weather import clean_weather

WINDOW = {"start": "2015-01-01", "end": "2016-12-31"}  # 731 days
BUILD = {
    "window": WINDOW,
    "min_years_covered": 2,
    "max_missing_target_frac": 0.01,  # 7.3 days of 731
    "max_gap_target_days": 7,
}


def _measurements() -> pd.DataFrame:
    dates = pd.date_range("2015-01-01", "2016-12-31", freq="D")
    rng = np.random.default_rng(0)
    frames = []
    for sid in (1, 2):
        y = 244 + np.cumsum(rng.normal(0, 0.05, len(dates)))
        frames.append(pd.DataFrame({"station_id": sid, "date": dates, "altitude": y}))
    meas = pd.concat(frames, ignore_index=True)
    meas.loc[(meas.station_id == 2) & (meas.date.between("2016-03-01", "2016-03-20")), "altitude"] = 0.0
    return meas


def test_zero_is_missing_drops_station_with_placeholder_zeros():
    kept = clean_target_series(_measurements(), "altitude", {**BUILD, "zero_is_missing": True})
    assert sorted(kept["unique_id"].unique()) == [1]  # station 2: 20 zero days > the allowed share and gap
    assert kept["y"].gt(0).all()


def test_zeros_are_kept_when_flag_is_off():
    kept = clean_target_series(_measurements(), "altitude", {**BUILD, "zero_is_missing": False})
    assert sorted(kept["unique_id"].unique()) == [1, 2]
    assert (kept["y"] == 0).sum() == 20


def _without_days(meas: pd.DataFrame, station: int, days: pd.DatetimeIndex) -> pd.DataFrame:
    return meas[~((meas.station_id == station) & meas.date.isin(days))]


def _kept_ids(meas: pd.DataFrame, **overrides) -> list[int]:
    cfg = {**BUILD, "zero_is_missing": False, **overrides}
    return sorted(clean_target_series(meas, "altitude", cfg)["unique_id"].unique())


def test_long_gap_drops_a_station_even_if_the_total_is_small():
    meas = _without_days(_measurements(), 1, pd.date_range("2015-06-01", periods=10))  # 1.4% of the days
    assert _kept_ids(meas, max_missing_target_frac=0.05, max_gap_target_days=7) == [2]
    assert _kept_ids(meas, max_missing_target_frac=0.05, max_gap_target_days=10) == [1, 2]


def test_many_short_gaps_are_limited_by_the_share_of_missing_days():
    days = pd.date_range("2015-01-05", periods=20, freq="30D")  # 20 isolated single-day gaps = 2.7%
    meas = _without_days(_measurements(), 1, days)
    assert _kept_ids(meas, max_missing_target_frac=0.02) == [2]
    assert _kept_ids(meas, max_missing_target_frac=0.05) == [1, 2]


@pytest.mark.parametrize(
    "days", [pd.date_range("2015-01-01", periods=10), pd.date_range("2016-12-22", "2016-12-31")], ids=["leading", "trailing"]
)
def test_gaps_at_the_edges_of_the_window_count(days):
    meas = _without_days(_measurements(), 1, days)
    assert _kept_ids(meas, max_missing_target_frac=0.05, max_gap_target_days=7) == [2]


def test_longest_gap():
    def gap(*flags: int) -> int:
        return longest_gap(np.array(flags, dtype=bool))

    assert longest_gap(np.array([], dtype=bool)) == 0
    assert gap(0, 0, 0) == 0
    assert gap(1, 1, 0, 1) == 2  # leading run
    assert gap(0, 1, 1, 1, 0, 1) == 3  # interior run
    assert gap(0, 1, 0, 1, 1) == 2  # trailing run
    assert gap(1, 1, 1, 1) == 4


def _weather(missing: dict[int, pd.DatetimeIndex]) -> pd.DataFrame:
    dates = pd.date_range(WINDOW["start"], WINDOW["end"])
    frames = []
    for loc, gone in missing.items():
        df = pd.DataFrame({"location_id": loc, "date": dates, "temperature_avg": np.linspace(0, 20, len(dates))})
        df.loc[df["date"].isin(gone), "temperature_avg"] = np.nan
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def test_clean_weather_limits_the_share_of_missing_days_but_not_gap_length():
    dates = pd.date_range(WINDOW["start"], WINDOW["end"])
    weather = _weather(
        {
            1: dates[::16][:44],  # 44 spread-out days = 6.0%  -> dropped
            2: dates[::25][:29],  # 29 days = 4.0%             -> kept
            3: dates[100:110],  # one 10-day gap = 1.4%      -> kept (no gap rule for weather)
        }
    )
    out = clean_weather(weather, ["temperature_avg"], {"window": WINDOW, "max_missing_weather_frac": 0.05})
    assert sorted(out["location_id"].unique()) == [2, 3]
    assert out["temperature_avg"].notna().all()  # kept locations are gap-filled


def test_fill_gaps_is_causal():
    nan = np.nan
    df = pd.DataFrame({"id": ["a"] * 6 + ["b"] * 3, "x": [nan, 1.0, nan, nan, 5.0, nan, 7.0, nan, 9.0]})
    out = fill_gaps(df, "id", ["x"])
    # the gap between 1 and 5 is carried forward (not interpolated); the leading NaN is back-filled
    assert out["x"].tolist() == [1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 7.0, 7.0, 9.0]


def test_clean_target_series_flags_filled_days():
    meas = _measurements()
    meas = meas[~((meas.station_id == 1) & meas.date.between("2015-06-01", "2015-06-03"))]  # 3 missing days
    out = clean_target_series(meas, "altitude", {**BUILD, "zero_is_missing": True})
    st1 = out[out.unique_id == 1].set_index("ds")
    assert (~st1["y_observed"]).sum() == 3
    assert not st1.loc["2015-06-01":"2015-06-03", "y_observed"].any()
    assert (st1.loc["2015-06-01":"2015-06-03", "y"] == st1.loc["2015-05-31", "y"]).all()  # last value carried
    assert st1["y_observed"].sum() == len(st1) - 3


def test_forecast_fill_uses_same_valid_day_from_previous_issue():
    idx = pd.date_range("2020-01-01", periods=4, freq="D")
    wide = pd.DataFrame(
        {f"fc_tx_h{k}": [10.0 * (d + 1) + k for d in range(4)] for k in range(3)}, index=idx
    )
    wide.iloc[2] = np.nan  # day 3 has no forecast at all
    out = _fill_from_previous_issue(wide)
    # lead k issued on day 3 = lead k+1 issued on day 2 (same valid day); the longest lead repeats itself
    assert out.iloc[2].tolist() == [wide.iloc[1]["fc_tx_h1"], wide.iloc[1]["fc_tx_h2"], wide.iloc[1]["fc_tx_h2"]]
    assert not out.isna().any().any()
    # nothing before the gap changed, and a later day is untouched
    assert out.iloc[:2].equals(wide.iloc[:2]) and out.iloc[3].equals(wide.iloc[3])


def test_forecast_fill_never_looks_ahead():
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    wide = pd.DataFrame({f"fc_tx_h{k}": [1.0, 2.0, np.nan, np.nan, 100.0] for k in range(2)}, index=idx)
    out = _fill_from_previous_issue(wide)
    assert out.iloc[2:4].max().max() < 100.0


# ------------------------------------------------------------------ coordinates
STATIONS = pd.DataFrame(
    {
        "id": [10, 20, 30],
        "name": ["Overridden (1)", "From DB", "Breg (S-3567)"],
        "group_name": ["Polje A", "Polje A", "Polje A"],
        "db_lat": [np.nan, 46.1, np.nan],
        "db_lng": [np.nan, 14.5, np.nan],
    }
)
ANCHOR = (46.3, 14.3)
GEOCODER_RESULTS = {
    "Polje A": [ANCHOR],
    # first candidate is far from the aquifer (wrong place with the same name), second is near
    "Breg": [(45.5, 16.0), (46.31, 14.31)],
}


def fake_geocoder(query: str):
    calls.append(query)
    return GEOCODER_RESULTS.get(query, [])


calls: list[str] = []


def test_pick_candidate_nearest_anchor():
    cands = [(45.5, 16.0), (46.31, 14.31)]
    assert pick_candidate(cands, ANCHOR) == (46.31, 14.31)
    assert pick_candidate(cands, None) == (45.5, 16.0)
    assert pick_candidate([], ANCHOR) is None


def test_resolve_coordinates_priority_and_anchor():
    calls.clear()
    out = resolve_coordinates(STATIONS, "groundwater", {10: (46.0, 14.0)}, fake_geocoder).set_index("station_id")
    assert out.loc[10, "coord_source"] == "override" and (out.loc[10, "lat"], out.loc[10, "lng"]) == (46.0, 14.0)
    assert out.loc[20, "coord_source"] == "db" and out.loc[20, "lat"] == 46.1
    assert out.loc[30, "coord_source"] == "geocoded" and out.loc[30, "lat"] == 46.31  # nearest the anchor
    assert out.loc[30, "anchor_km"] < 5
    assert calls.count("Polje A") == 1  # anchor geocoded once, not per station; override/DB never geocoded


def test_failed_geocoding_is_rejected_by_validation():
    stations = STATIONS.iloc[[2]].assign(name="Unknown place")
    out = resolve_coordinates(stations, "groundwater", {}, lambda q: [])
    assert out["coord_source"].iloc[0] == "failed"
    with pytest.raises(ValueError, match="outside Slovenia"):
        validate_mapping(out)


def test_validate_mapping_rejects_points_outside_slovenia():
    mapping = pd.DataFrame(
        {"station_id": [1, 2], "name": ["a", "b"], "lat": [46.0, 25.16], "lng": [14.5, 82.14]}
    )
    with pytest.raises(ValueError, match="outside Slovenia"):
        validate_mapping(mapping)
    validate_mapping(mapping.iloc[[0]])  # fine on its own, and works without the optional columns


def test_build_mapping_assigns_nearest_weather_location():
    locations = pd.DataFrame(
        {"id": [100, 200], "name": ["near", "far"], "lat": [46.11, 46.8], "lng": [14.51, 15.9]}
    )
    out = build_mapping(STATIONS.iloc[[1]], "groundwater", locations, fake_geocoder, overrides={})
    assert out["location_id"].iloc[0] == 100
    assert out["distance_km"].iloc[0] < 3
    assert out["coord_source"].iloc[0] == "db"


def test_consensus_anchor_when_group_name_cannot_be_geocoded():
    """Aquifer name unknown to the geocoder: 3 stations agree, the 4th has a same-named place far away."""
    stations = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "name": ["Aa", "Bb", "Cc", "Dd"],
            "group_name": ["Polje X"] * 4,
            "db_lat": np.nan,
            "db_lng": np.nan,
        }
    )
    results = {
        "Aa": [(46.00, 14.00)],
        "Bb": [(46.05, 14.05)],
        "Cc": [(46.02, 14.10)],
        "Dd": [(45.50, 16.00), (46.03, 14.02)],  # first candidate is the wrong homonym
    }
    out = resolve_coordinates(stations, "groundwater", {}, lambda q: results.get(q, [])).set_index("station_id")
    assert (out.loc[4, "lat"], out.loc[4, "lng"]) == (46.03, 14.02)
    assert out["anchor_km"].max() < 15

    # with only two stations there is no consensus: first candidate, no anchor
    two = resolve_coordinates(stations.iloc[[2, 3]], "groundwater", {}, lambda q: results.get(q, [])).set_index("station_id")
    assert (two.loc[4, "lat"], two.loc[4, "lng"]) == (45.50, 16.00)
    assert two["anchor_km"].isna().all()
