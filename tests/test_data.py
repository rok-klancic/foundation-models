"""Data-pipeline tests on synthetic inputs (no database, no network)."""

import numpy as np
import pandas as pd
import pytest

from foundation_models.data.stations import (
    build_mapping,
    clean_target_series,
    pick_candidate,
    resolve_coordinates,
    validate_mapping,
)

BUILD = {
    "window": {"start": "2015-01-01", "end": "2016-12-31"},
    "min_years_covered": 2,
    "min_rows": 0,
    "max_missing_target": 5,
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
    assert sorted(kept["unique_id"].unique()) == [1]  # station 2: 20 zero days > max_missing_target
    assert kept["y"].gt(0).all()


def test_zeros_are_kept_when_flag_is_off():
    kept = clean_target_series(_measurements(), "altitude", {**BUILD, "zero_is_missing": False})
    assert sorted(kept["unique_id"].unique()) == [1, 2]
    assert (kept["y"] == 0).sum() == 20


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
