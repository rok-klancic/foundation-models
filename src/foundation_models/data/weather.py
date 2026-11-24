"""Observed daily weather: filtering of locations and gap filling."""

from __future__ import annotations

from typing import Any

import pandas as pd

from foundation_models.data.stations import daily_index, fill_gaps, reindex_daily

# The weather features used as past covariates (a subset of the `weather` table).
# Dew point / pressure were dropped as redundant, sun_duration / snow_depth for missing values.
WEATHER_FEATURES = [
    "precipitation",
    "snow_accumulation",
    "temperature_avg",
    "temperature_min",
    "temperature_max",
    "cloud_cover_avg",
    "cloud_cover_min",
    "cloud_cover_max",
    "humidity_avg",
    "humidity_min",
    "humidity_max",
    "precipitation_probability_avg",
    "precipitation_probability_min",
    "precipitation_probability_max",
    "precipitation_intensity_avg",
    "precipitation_intensity_min",
    "precipitation_intensity_max",
]


def clean_weather(weather: pd.DataFrame, features: list[str], build_cfg: dict[str, Any]) -> pd.DataFrame:
    """Raw weather -> complete daily frame ``[location_id, date, *features]`` for kept locations.

    A location is kept if it has data in every year of the window and at most the share
    ``max_missing_weather_frac`` of the window's days missing in every feature after daily reindexing.
    There is no gap-length rule: a gap in a covariate does not remove any training or scoring row.
    """
    start, end = build_cfg["window"]["start"], build_cfg["window"]["end"]
    n_years = len(pd.date_range(start, end).year.unique())

    weather = weather[(weather["date"] >= start) & (weather["date"] <= end)]
    years = weather.groupby("location_id")["date"].apply(lambda s: s.dt.year.nunique())
    weather = weather[weather["location_id"].isin(years[years == n_years].index)]

    daily = reindex_daily(weather, "location_id", "date", features, start, end)
    missing = daily.groupby("location_id")[features].apply(lambda g: g.isna().sum().max())
    keep = missing[missing / len(daily_index(start, end)) <= build_cfg["max_missing_weather_frac"]].index
    daily = daily[daily["location_id"].isin(keep)]
    return fill_gaps(daily, "location_id", features)
