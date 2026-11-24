"""Target-station cleaning and the station -> weather-location mapping."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from foundation_models.paths import COORD_OVERRIDES_PATH, REFERENCES_DIR, station_mapping_path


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
    """Causal gap filling (per group): carry the last observed value forward.

    Only past values are used, so a filled day never encodes what happens after the gap. A gap at the
    very start of the series has no past value and is back-filled instead; the series must be sorted
    by date within each group (``reindex_daily`` guarantees this).
    """
    df = df.copy()
    grouped = df.groupby(id_col)
    for col in value_cols:
        df[col] = grouped[col].transform(lambda s: s.ffill().bfill())
    return df


def longest_gap(missing: np.ndarray) -> int:
    """Length of the longest run of ``True`` in a 1-D boolean array (0 if there is none)."""
    padded = np.concatenate([[0], np.asarray(missing, dtype=np.int8), [0]])
    step = np.diff(padded)
    starts, ends = np.flatnonzero(step == 1), np.flatnonzero(step == -1)
    return int((ends - starts).max()) if len(starts) else 0


def clean_target_series(meas: pd.DataFrame, target: str, build_cfg: dict[str, Any]) -> pd.DataFrame:
    """Raw measurements -> complete daily series ``[unique_id(int), ds, y, y_observed]`` for kept stations.

    Gaps are filled causally (``fill_gaps``); ``y_observed`` is False on the filled days.

    Station filters (hard constraints, thresholds from the data config), in this order:
    1. data in at least ``min_years_covered`` years of the window,
    2. at most ``max_missing_target_frac`` of the window's days missing after daily reindexing,
    3. no run of missing days longer than ``max_gap_target_days`` (a gap at the start or the end of
       the window counts as well).

    With ``zero_is_missing`` an exact 0.0 is first turned into NaN (a placeholder in the groundwater
    table), so such days count as missing in the filters above and a station with too many is dropped.
    """
    start, end = build_cfg["window"]["start"], build_cfg["window"]["end"]
    years = pd.date_range(start, end).year.unique()

    if build_cfg.get("zero_is_missing", False):
        zeros = meas[target] == 0
        if zeros.any():
            counts = meas.loc[zeros, "station_id"].value_counts().sort_index()
            print(f"[stations] {target}==0 treated as missing: {counts.to_dict()}")
            meas = meas.assign(**{target: meas[target].mask(zeros)})
    meas = meas.dropna(subset=[target])
    years_per_station = meas.groupby("station_id")["date"].apply(lambda s: s.dt.year.nunique())
    keep = years_per_station[years_per_station >= build_cfg["min_years_covered"]].index
    if build_cfg["min_years_covered"] > len(years):
        raise ValueError("min_years_covered is larger than the number of years in the window")
    meas = meas[meas["station_id"].isin(keep)]

    daily = reindex_daily(meas, "station_id", "date", [target], start, end)
    n_days = len(daily_index(start, end))
    by_station = daily[target].isna().groupby(daily["station_id"])
    too_many = by_station.sum() / n_days > build_cfg["max_missing_target_frac"]
    too_long = by_station.apply(lambda s: longest_gap(s.to_numpy())) > build_cfg["max_gap_target_days"]
    print(
        f"[stations] {target}: {len(too_many)} stations with data in >= {build_cfg['min_years_covered']} years; "
        f"dropped {int(too_many.sum())} for > {build_cfg['max_missing_target_frac']:.0%} missing days, "
        f"{int((~too_many & too_long).sum())} more for a gap > {build_cfg['max_gap_target_days']} days"
    )
    daily = daily[daily["station_id"].isin(too_many.index[~(too_many | too_long)])]

    # Remember which days were really measured: filled days are not scored in the evaluation.
    observed = daily[target].notna()
    daily = fill_gaps(daily, "station_id", [target])
    daily["y_observed"] = observed.to_numpy()
    print(f"[stations] {target}: {int((~observed).sum())} of {len(daily)} station-days filled")
    return daily.rename(columns={"station_id": "unique_id", "date": "ds", target: "y"})


# --------------------------------------------------------------------------------------
# Station coordinates
# --------------------------------------------------------------------------------------
#: Slovenia's bounding box; every station coordinate must fall inside it.
SLOVENIA_LAT = (45.4, 46.9)
SLOVENIA_LNG = (13.3, 16.7)
#: a geocoded station further than this from its aquifer / watercourse is reported for review
ANCHOR_WARN_KM = 20.0

#: ``geocode_fn(query) -> candidate (lat, lng) points`` (best first); injectable so tests need no network
GeocodeFn = Callable[[str], list[tuple[float, float]]]


def clean_station_name(name: str, dataset: str) -> str:
    """Make a station name geocodable (rules carried over from the original notebooks)."""
    name = re.sub(r"\s*\(.*?\)", "", name)  # drop "(3471)"-style suffixes
    if dataset == "groundwater":
        name = re.sub(r"^Lj[^-]*-", "Ljubljana ", name)
    else:
        name = re.sub(r"\b(I|II|III|IV)\b", "", name)  # Roman numerals
        name = re.sub(r"\b(11 )\b", "", name)
    return name.strip()


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    from geopy.distance import distance

    return float(distance(a, b).km)


def nominatim_geocoder(delay: float = 1.0, retries: int = 3) -> GeocodeFn:
    """Geocoder restricted to Slovenia that returns up to 10 candidates (needs network, 1 request/s)."""
    from geopy.exc import GeocoderServiceError, GeocoderTimedOut
    from geopy.geocoders import Nominatim

    geolocator = Nominatim(user_agent="geocoder_for_slovenia")

    def lookup(query: str) -> list[tuple[float, float]]:
        for _ in range(retries):
            try:
                found = geolocator.geocode(query, exactly_one=False, limit=10, country_codes="si")
                time.sleep(delay)  # Nominatim allows 1 query/second
                return [(loc.latitude, loc.longitude) for loc in found or []]
            except (GeocoderTimedOut, GeocoderServiceError):
                time.sleep(delay)
        return []

    return lookup


def pick_candidate(
    candidates: list[tuple[float, float]], anchor: tuple[float, float] | None
) -> tuple[float, float] | None:
    """The candidate nearest ``anchor`` (the first one if there is no anchor)."""
    if not candidates:
        return None
    if anchor is None:
        return candidates[0]
    return min(candidates, key=lambda c: distance_km(c, anchor))


#: an aquifer whose name cannot be geocoded is anchored on the median of its stations if it has this many
MIN_CONSENSUS_STATIONS = 3


def median_point(points: list[tuple[float, float]]) -> tuple[float, float]:
    arr = np.asarray(points, dtype=float)
    return float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))


def load_overrides(dataset: str, path=COORD_OVERRIDES_PATH) -> dict[int, tuple[float, float]]:
    """Manual coordinates ``references/station_coordinates_overrides.csv`` -> ``{station_id: (lat, lng)}``."""
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df[df["dataset"] == dataset]
    return {int(r.station_id): (float(r.lat), float(r.lng)) for r in df.itertuples()}


def resolve_coordinates(
    stations: pd.DataFrame,
    dataset: str,
    overrides: dict[int, tuple[float, float]],
    geocode_fn: GeocodeFn,
) -> pd.DataFrame:
    """Coordinates for every station, in priority order: manual override > DB location > geocoding.

    ``stations`` comes from ``sources.read_stations`` (``id, name, group_name, db_lat, db_lng``).
    A geocoded station is placed at the candidate nearest to an anchor: its aquifer / watercourse
    geocoded by name (once per group), or, when that fails, the median of the group's stations
    (needs ``MIN_CONSENSUS_STATIONS``). This is what rejects same-named places elsewhere. Returns ``station_id, name, group_name,
    geocode_query, lat, lng, coord_source, anchor_km`` (``coord_source``: override | db | geocoded |
    failed; ``anchor_km`` is NaN unless geocoded with an anchor).
    """
    name_anchors: dict[str, tuple[float, float] | None] = {}

    def name_anchor(group: Any) -> tuple[float, float] | None:
        if group is None or pd.isna(group):
            return None
        if group not in name_anchors:
            candidates = geocode_fn(str(group))
            name_anchors[group] = candidates[0] if candidates else None
        return name_anchors[group]

    rows: list[dict[str, Any]] = []
    pending: list[tuple[int, list[tuple[float, float]]]] = []  # (row position, geocode candidates)
    for st in stations.itertuples(index=False):
        sid = int(st.id)
        query = clean_station_name(st.name, dataset)
        row = {
            "station_id": sid, "name": st.name, "group_name": st.group_name, "geocode_query": query,
            "lat": float("nan"), "lng": float("nan"), "coord_source": "failed", "anchor_km": float("nan"),
        }
        if sid in overrides:
            row.update(lat=overrides[sid][0], lng=overrides[sid][1], coord_source="override")
        elif pd.notna(st.db_lat) and pd.notna(st.db_lng):
            row.update(lat=float(st.db_lat), lng=float(st.db_lng), coord_source="db")
        else:
            pending.append((len(rows), geocode_fn(query)))
        rows.append(row)

    # Points each group is known to contain: fixed coordinates plus every station's best-guess candidate.
    group_points: dict[Any, list[tuple[float, float]]] = {}
    for row in rows:
        if row["coord_source"] != "failed":
            group_points.setdefault(row["group_name"], []).append((row["lat"], row["lng"]))
    for i, cands in pending:
        if cands:
            group_points.setdefault(rows[i]["group_name"], []).append(cands[0])

    for i, cands in pending:
        group = rows[i]["group_name"]
        # Anchor: the group's own geocoded name, else the consensus (median) of >= 3 member stations.
        anchor = name_anchor(group)
        if anchor is None and len(group_points.get(group, [])) >= MIN_CONSENSUS_STATIONS:
            anchor = median_point(group_points[group])
        pick = pick_candidate(cands, anchor)
        if pick is not None:
            rows[i].update(lat=pick[0], lng=pick[1], coord_source="geocoded")
            if anchor is not None:
                rows[i]["anchor_km"] = distance_km(pick, anchor)
    return pd.DataFrame(rows)


def validate_mapping(mapping: pd.DataFrame) -> None:
    """Raise if any coordinate is missing or outside Slovenia; print geocoded stations to review."""
    lat, lng = mapping["lat"], mapping["lng"]
    bad = mapping[
        lat.isna() | lng.isna() | ~lat.between(*SLOVENIA_LAT) | ~lng.between(*SLOVENIA_LNG)
    ]
    if not bad.empty:
        listing = bad[["station_id", "name", "lat", "lng"]].to_string(index=False)
        raise ValueError(
            "Station coordinates missing or outside Slovenia:\n"
            f"{listing}\n"
            "Re-run `fm-data build --regeocode` and/or add the station to "
            f"{COORD_OVERRIDES_PATH.name} (columns: dataset,station_id,lat,lng,note)."
        )
    if "anchor_km" in mapping:
        far = mapping[(mapping["coord_source"] == "geocoded") & (mapping["anchor_km"] > ANCHOR_WARN_KM)]
        if not far.empty:
            cols = ["station_id", "name", "group_name", "lat", "lng", "anchor_km"]
            print(
                f"[stations] WARNING: {len(far)} geocoded stations are > {ANCHOR_WARN_KM:.0f} km from "
                f"their aquifer/watercourse; check them or add overrides:\n"
                f"{far[cols].round(1).to_string(index=False)}"
            )


# --------------------------------------------------------------------------------------
# Station -> weather location mapping
# --------------------------------------------------------------------------------------
def nearest_location(stations: pd.DataFrame, locations: pd.DataFrame) -> pd.DataFrame:
    """Geodesically nearest weather location per station: frame indexed by ``station_id`` with
    columns ``location_id, location_name, distance_km``."""
    rows = {}
    for st in stations.itertuples():
        best, best_d = None, float("inf")
        for loc in locations.itertuples():
            d = distance_km((st.lat, st.lng), (loc.lat, loc.lng))
            if d < best_d:
                best, best_d = loc, d
        rows[st.station_id] = {
            "location_id": best.id,
            "location_name": best.name,
            "distance_km": best_d,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("station_id")


MAPPING_COLUMNS = [
    "station_id", "name", "group_name", "geocode_query", "lat", "lng", "coord_source", "anchor_km",
    "location_id", "location_name", "distance_km",
]


def build_mapping(
    stations: pd.DataFrame,
    dataset: str,
    locations: pd.DataFrame,
    geocode_fn: GeocodeFn,
    overrides: dict[int, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Coordinates (override > DB > geocoding), validated, plus the nearest weather location."""
    overrides = load_overrides(dataset) if overrides is None else overrides
    mapping = resolve_coordinates(stations, dataset, overrides, geocode_fn)
    validate_mapping(mapping)
    unverified = mapping[(mapping["coord_source"] == "geocoded") & mapping["anchor_km"].isna()]
    if not unverified.empty:
        print(
            f"[stations] {len(unverified)} geocoded stations have no anchor (group name not geocodable and "
            f"fewer than {MIN_CONSENSUS_STATIONS} stations), so their position is UNVERIFIED:\n"
            + unverified[["station_id", "name", "group_name", "lat", "lng"]].to_string(index=False)
        )
    nearest = nearest_location(mapping, locations)
    mapping = mapping.merge(nearest, left_on="station_id", right_index=True)
    return mapping[MAPPING_COLUMNS]


def load_mapping(dataset: str) -> pd.DataFrame:
    """Cached mapping ``station_id, name, lat, lng, location_id, ...`` from references/."""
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
