"""Target-station cleaning and the station -> weather-location mapping."""

from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd

from foundation_models.paths import REFERENCES_DIR, station_mapping_path


def daily_index(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="D")


def reindex_daily(
    df: pd.DataFrame, id_col: str, date_col: str, value_cols: list[str], start: str, end: str
) -> pd.DataFrame:
    """Reindex every group to the full daily range; missing days become NaN rows.

    Returns a frame with columns ``[id_col, date_col, *value_cols]``.
    """
    df = df.drop_duplicates([id_col, date_col], keep="last")
    full = pd.MultiIndex.from_product(
        [sorted(df[id_col].unique()), daily_index(start, end)], names=[id_col, date_col]
    )
    out = df.set_index([id_col, date_col])[value_cols].reindex(full)
    return out.reset_index()


def fill_gaps(df: pd.DataFrame, id_col: str, value_cols: list[str]) -> pd.DataFrame:
    """Linear interpolation inside gaps, then forward/backward fill at the edges (per group)."""
    df = df.copy()
    grouped = df.groupby(id_col)
    for col in value_cols:
        df[col] = grouped[col].transform(lambda s: s.interpolate(method="linear").ffill().bfill())
    return df


def clean_target_series(meas: pd.DataFrame, target: str, build_cfg: dict[str, Any]) -> pd.DataFrame:
    """Raw measurements -> complete daily series ``[unique_id(int), ds, y]`` for kept stations.

    Station filters (same as the original notebooks, thresholds from the data config):
    1. data in every year of the window, 2. at least ``min_rows`` raw rows,
    3. at most ``max_missing_target`` missing days after daily reindexing.
    """
    start, end = build_cfg["window"]["start"], build_cfg["window"]["end"]
    years = pd.date_range(start, end).year.unique()

    meas = meas.dropna(subset=[target])
    years_per_station = meas.groupby("station_id")["date"].apply(lambda s: s.dt.year.nunique())
    keep = years_per_station[years_per_station >= build_cfg["min_years_covered"]].index
    if build_cfg["min_years_covered"] > len(years):
        raise ValueError("min_years_covered is larger than the number of years in the window")
    meas = meas[meas["station_id"].isin(keep)]

    rows_per_station = meas.groupby("station_id").size()
    keep = rows_per_station[rows_per_station >= build_cfg.get("min_rows", 0)].index
    meas = meas[meas["station_id"].isin(keep)]

    daily = reindex_daily(meas, "station_id", "date", [target], start, end)
    missing = daily.groupby("station_id")[target].apply(lambda s: s.isna().sum())
    keep = missing[missing <= build_cfg["max_missing_target"]].index
    daily = daily[daily["station_id"].isin(keep)]

    daily = fill_gaps(daily, "station_id", [target])
    return daily.rename(columns={"station_id": "unique_id", "date": "ds", target: "y"})


# --------------------------------------------------------------------------------------
# Station -> weather location mapping
# --------------------------------------------------------------------------------------
def clean_station_name(name: str, dataset: str) -> str:
    """Make a station name geocodable (rules carried over from the original notebooks)."""
    name = re.sub(r"\s*\(.*?\)", "", name)  # drop "(3471)"-style suffixes
    if dataset == "groundwater":
        name = re.sub(r"^Lj[^-]*-", "Ljubljana ", name)
    else:
        name = re.sub(r"\b(I|II|III|IV)\b", "", name)  # Roman numerals
        name = re.sub(r"\b(11 )\b", "", name)
    return name.strip()


def geocode_stations(stations: pd.DataFrame, dataset: str, delay: float = 1.0) -> pd.DataFrame:
    """Look up lat/lng of each station name with Nominatim (needs network, 1 request/second)."""
    from geopy.exc import GeocoderServiceError, GeocoderTimedOut
    from geopy.geocoders import Nominatim

    geolocator = Nominatim(user_agent="geocoder_for_slovenia")

    def lookup(place: str, retries: int = 3) -> tuple[float | None, float | None]:
        for _ in range(retries):
            try:
                loc = geolocator.geocode(place)
                time.sleep(delay)  # Nominatim allows 1 query/second
                return (loc.latitude, loc.longitude) if loc else (None, None)
            except (GeocoderTimedOut, GeocoderServiceError):
                time.sleep(delay)
        return None, None

    out = stations[["id", "name"]].copy()
    out["geocode_query"] = out["name"].map(lambda n: clean_station_name(n, dataset))
    coords = out["geocode_query"].map(lookup)
    out["lat"] = [c[0] for c in coords]
    out["lng"] = [c[1] for c in coords]
    return out.rename(columns={"id": "station_id"})


def nearest_location(
    stations: pd.DataFrame, locations: pd.DataFrame
) -> pd.Series:
    """Id of the geodesically nearest weather location for each station (indexed by station_id)."""
    from geopy.distance import distance

    result = {}
    for _, st in stations.iterrows():
        best, best_d = None, float("inf")
        for _, loc in locations.iterrows():
            d = distance((st["lat"], st["lng"]), (loc["lat"], loc["lng"])).km
            if d < best_d:
                best, best_d = loc["id"], d
        result[st["station_id"]] = best
    return pd.Series(result, name="location_id")


def load_mapping(dataset: str) -> pd.DataFrame:
    """Cached mapping ``station_id, name, lat, lng, location_id`` from references/."""
    path = station_mapping_path(dataset)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create it once with `fm-data build --dataset {dataset} --regeocode` "
            "(needs network access for Nominatim)."
        )
    return pd.read_csv(path)


def save_mapping(dataset: str, mapping: pd.DataFrame) -> None:
    REFERENCES_DIR.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(station_mapping_path(dataset), index=False)
