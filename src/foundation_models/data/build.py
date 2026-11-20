"""Build a processed dataset (target + observed weather + weather forecasts) as long parquet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from foundation_models.config import load_data_config
from foundation_models.data import sources
from foundation_models.data.forecasts import build_forecast_frame
from foundation_models.data.stations import (
    clean_target_series,
    geocode_stations,
    load_mapping,
    nearest_location,
    save_mapping,
)
from foundation_models.data.weather import WEATHER_FEATURES, clean_weather
from foundation_models.paths import PROCESSED_DIR, processed_path

DATASETS = ["groundwater", "surface_water"]


def build_dataset(dataset: str, regeocode: bool = False) -> Path:
    """Run the full pipeline for one dataset and write ``data/processed/<dataset>.parquet``."""
    cfg = load_data_config(dataset)
    build, target = cfg["build"], cfg["target"]
    start, end = build["window"]["start"], build["window"]["end"]

    print(f"[{dataset}] reading target measurements ({target})")
    meas = sources.read_measurements(build["table_measurements"], target, start, end)
    series = clean_target_series(meas, target, build)
    station_ids = sorted(series["unique_id"].unique())
    print(f"[{dataset}] {len(station_ids)} stations kept")

    print(f"[{dataset}] cleaning observed weather")
    weather = clean_weather(sources.read_weather(WEATHER_FEATURES), WEATHER_FEATURES, build)
    locations = sources.read_locations()
    locations = locations[locations["id"].isin(weather["location_id"].unique())]

    mapping = _station_mapping(dataset, build, station_ids, locations, regeocode)
    series = series.merge(
        mapping[["station_id", "location_id"]], left_on="unique_id", right_on="station_id", how="left"
    ).drop(columns="station_id")
    weather = weather.rename(columns={"date": "ds"})
    df = series.merge(weather, on=["location_id", "ds"], how="left").drop(columns="location_id")

    print(f"[{dataset}] building weather-forecast features")
    # The yearly CSVs are keyed by *valid* date, so forecasts issued in the last days of the window
    # for the following days live in the next year's file.
    raw_fc = sources.read_forecast_csvs(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    df = df.merge(build_forecast_frame(raw_fc, build), on="ds", how="left")

    df["unique_id"] = df["unique_id"].astype(int).astype(str)
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    bad = df.isna().sum()
    if bad.any():
        raise ValueError(f"NaNs left in processed data:\n{bad[bad > 0]}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = processed_path(dataset)
    df.to_parquet(out, index=False)
    print(f"[{dataset}] wrote {out}  shape={df.shape}")
    return out


def _station_mapping(
    dataset: str, build: dict, station_ids: list, locations: pd.DataFrame, regeocode: bool
) -> pd.DataFrame:
    if regeocode:
        stations = sources.read_stations(build["table_stations"])
        stations = stations[stations["id"].isin(station_ids)]
        mapping = geocode_stations(stations, dataset)
        if mapping[["lat", "lng"]].isna().any().any():
            bad = mapping[mapping[["lat", "lng"]].isna().any(axis=1)]["station_id"].tolist()
            raise RuntimeError(f"Geocoding failed for stations {bad}; fix names and retry.")
        mapping["location_id"] = mapping["station_id"].map(nearest_location(mapping, locations))
        save_mapping(dataset, mapping)
        return mapping

    mapping = load_mapping(dataset)
    missing = set(station_ids) - set(mapping["station_id"])
    if missing:
        raise ValueError(f"Stations {sorted(missing)} missing from the cached mapping; use --regeocode.")
    mapping = mapping[mapping["station_id"].isin(station_ids)]
    unusable = set(mapping["location_id"]) - set(locations["id"])
    if unusable:
        raise ValueError(
            f"Cached mapping points to weather locations {sorted(unusable)} that were filtered out; "
            "use --regeocode."
        )
    return mapping
