"""Raw data readers. Tables are selected by NAME (the old notebooks used table positions)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from foundation_models.paths import FORECAST_CSV_DIR, SQLITE_PATH


def _connect(path: Path = SQLITE_PATH) -> sqlite3.Connection:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"SQLite database not found at {path}. Place data.db in data/external/."
        )
    return sqlite3.connect(path)


# station table -> (parent table, foreign-key column): aquifer / watercourse the station belongs to
_STATION_PARENTS = {
    "aquifer_stations": ("aquifers", "aquifer_id"),
    "watercourse_stations": ("watercourses", "watercourse_id"),
}


def read_stations(table: str, path: Path = SQLITE_PATH) -> pd.DataFrame:
    """Station metadata with the coordinates the DB itself holds.

    Columns: ``id, name, group_name`` (aquifer / watercourse name), ``db_lat, db_lng, db_location_name``
    (NaN where the station has no location: ``location_id`` 0 or missing in ``locations``).
    """
    parent, fk = _STATION_PARENTS[table]
    query = (
        "SELECT s.id AS id, s.name AS name, g.name AS group_name, "
        "l.lat AS db_lat, l.lng AS db_lng, l.name AS db_location_name "
        f"FROM {table} s "
        f"LEFT JOIN {parent} g ON g.id = s.{fk} "
        "LEFT JOIN locations l ON l.id = s.location_id AND s.location_id != 0"
    )
    with _connect(path) as conn:
        return pd.read_sql_query(query, conn)


def read_measurements(
    table: str,
    target: str,
    start: str,
    end: str,
    path: Path = SQLITE_PATH,
) -> pd.DataFrame:
    """Raw target measurements in [start, end]: columns ``station_id, date, <target>``."""
    query = (
        f"SELECT station_id, date, {target} FROM {table} "
        "WHERE date >= ? AND date <= ?"
    )
    with _connect(path) as conn:
        df = pd.read_sql_query(query, conn, params=(start, end))
    df["date"] = pd.to_datetime(df["date"])
    return df


def read_locations(path: Path = SQLITE_PATH) -> pd.DataFrame:
    """Weather locations: ``id, name, lat, lng``."""
    with _connect(path) as conn:
        return pd.read_sql_query("SELECT id, name, lat, lng FROM locations", conn)


def read_weather(features: list[str], path: Path = SQLITE_PATH) -> pd.DataFrame:
    """Daily observed weather: ``location_id, date, <features>`` (date = UTC day of the Unix time)."""
    cols = ", ".join(["location_id", "time", *features])
    with _connect(path) as conn:
        df = pd.read_sql_query(f"SELECT {cols} FROM weather", conn)
    df["date"] = pd.to_datetime(df.pop("time"), unit="s").dt.normalize()
    return df


def read_forecast_csvs(
    first_year: int,
    last_year: int,
    directory: Path = FORECAST_CSV_DIR,
    region: str = "SLOVENIA_1reg",
) -> pd.DataFrame:
    """Concatenate the yearly weather-forecast CSVs (one row per issue date x lead time)."""
    frames = []
    for year in range(first_year, last_year + 1):
        file = Path(directory) / f"fcast_{region}_{year}.csv"
        if not file.exists():
            raise FileNotFoundError(f"Forecast file not found: {file}")
        frames.append(pd.read_csv(file))
    return pd.concat(frames, ignore_index=True)
