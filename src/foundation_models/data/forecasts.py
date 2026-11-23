"""Weather forecasts (SLOVENIA_1reg CSVs) -> one wide row per issue date.

Raw data has one row per (issue date, valid date). We pivot the lead time
``h = valid - issued`` (0..5 days) into columns ``fc_<variable>_h<h>``, so that the row of
issue date ``t`` holds everything that was *known at t* about the weather on day ``t + h``.
Text variables are mapped to ordinal codes (cloud cover, rainfall, wind) or one-hot encoded.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

ID_COLUMNS = ["domain_meteosiId", "valid_UTC", "tsValid_issued"]
NUMERIC_VARIABLES = ["tn", "tx"]  # min / max temperature forecast

# Text -> ordinal code (cloud cover, rainfall, wind). Unknown strings become NaN and are
# reported by `build_forecast_frame` so the dictionaries can be extended.
ORDINAL_MAPS: dict[str, dict[str, int]] = {
    "nn_decodeText": {
        "J": 0, "PJ": 1, "DO": 2, "PO": 3, "O": 4, "M": 5,
        "1/8 .. 2/8": 0, "3/8 .. 4/8": 1, "4/8 .. 5/8": 2,
        "5/8 .. 6/8": 3, "6/8 .. 7/8": 4, "7/8 .. 8/8": 5,
    },
    "rr_decodeText": {
        "0": 0, "0 .. 0.1": 1, "0.2 .. 0.4": 2, "[-] 0.0 .. 0.4 (<5)": 1,
        "0.4 ..0.8": 2, "[0] 0.4 ..1.2 (5 do 15)": 2, "mod": 2, "0.8 .. 2": 3,
        "[0] 1.2 .. 2.5 ( 15 do 30)": 3, "[+] 2.5 .. 4 ( 30 do 50)": 4, "[+] > 4 ( > 50)": 5,
    },
    "ff_decodeText": {
        "0": 0, "0 .. 1": 1, "1 .. 3": 1, "0 .. 2": 1, "< 2": 1, "2 .. 5": 2,
        "3 .. 5": 2, "5 .. 8": 3, "5 .. 10": 3, "10 .. 15": 4, "15 .. 20": 5,
        "20 .. 25": 6, "> 25": 7,
    },
}

FORECAST_PREFIX = "fc_"


def _slug(value: object) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_")


def forecast_columns(df: pd.DataFrame, lead: int | None = None) -> list[str]:
    """Forecast columns of a processed frame, optionally only those for one lead time."""
    cols = [c for c in df.columns if c.startswith(FORECAST_PREFIX)]
    if lead is not None:
        cols = [c for c in cols if c.endswith(f"_h{lead}")]
    return cols


def build_forecast_frame(raw: pd.DataFrame, build_cfg: dict[str, Any]) -> pd.DataFrame:
    """Raw forecast rows -> daily frame indexed by issue date with ``fc_<var>_h<lead>`` columns."""
    start, end = pd.Timestamp(build_cfg["window"]["start"]), pd.Timestamp(build_cfg["window"]["end"])
    df = raw.copy()

    # Drop columns that are mostly missing, and icon columns.
    keep = [c for c in df.columns if c in ID_COLUMNS or df[c].isna().mean() <= 0.05]
    df = df[[c for c in keep if "icon" not in c]]

    df["issued"] = pd.to_datetime(df["tsValid_issued"]).dt.normalize()
    df["valid"] = pd.to_datetime(df["valid_UTC"]).dt.normalize()
    df["lead"] = (df["valid"] - df["issued"]).dt.days
    df = df[(df["issued"] >= start) & (df["issued"] <= end) & (df["lead"] >= 0)]
    df = df.sort_values(["issued", "lead"]).drop_duplicates(["issued", "lead"], keep="last")

    variables = [c for c in df.columns if c not in ID_COLUMNS + ["issued", "valid", "lead"]]
    parts: list[pd.DataFrame] = []
    for var in variables:
        col = df[var]
        if var in ORDINAL_MAPS:
            unknown = sorted(set(col.dropna().unique()) - set(ORDINAL_MAPS[var]))
            if unknown:
                print(f"[forecasts] {var}: unmapped values {unknown} -> NaN")
            wide = pd.DataFrame({var: col.map(ORDINAL_MAPS[var])})
        elif var in NUMERIC_VARIABLES or pd.api.types.is_numeric_dtype(col):
            wide = pd.DataFrame({var: col})
        else:  # categorical text -> one-hot
            wide = pd.get_dummies(col, dtype=float)
            wide.columns = [f"{var}__{_slug(c)}" for c in wide.columns]
            wide.loc[col.isna().to_numpy(), :] = float("nan")
        wide["issued"], wide["lead"] = df["issued"].to_numpy(), df["lead"].to_numpy()
        parts.append(wide.set_index(["issued", "lead"]))

    long = pd.concat(parts, axis=1)
    wide = long.unstack("lead").copy()
    wide.columns = [f"{FORECAST_PREFIX}{var}_h{lead}" for var, lead in wide.columns]

    # Complete daily index, then fill causally from earlier issue dates.
    wide = _fill_from_previous_issue(wide.reindex(pd.date_range(start, end, freq="D")))
    wide.index.name = "ds"
    return wide.copy().reset_index()


_COLUMN_RE = re.compile(rf"^({FORECAST_PREFIX}.+)_h(\d+)$")


def _fill_from_previous_issue(wide: pd.DataFrame) -> pd.DataFrame:
    """Fill missing ``fc_<var>_h<k>`` cells using only forecasts issued on earlier days.

    The best substitute for the lead-``k`` forecast issued on day ``t`` is what was known about the
    same valid day ``t+k`` the day before, i.e. the lead-``k+1`` forecast issued on ``t-1`` (for the
    longest lead, which has no such forecast, the same lead of ``t-1``). Days are processed in order,
    so gaps of several days chain backwards. Cells with no earlier issue date (the very start of the
    window) are back-filled.
    """
    cols = list(wide.columns)
    position = {c: i for i, c in enumerate(cols)}
    source = np.arange(len(cols))  # column to copy from when column i is missing
    for c in cols:
        match = _COLUMN_RE.match(c)
        if match:
            source[position[c]] = position.get(f"{match.group(1)}_h{int(match.group(2)) + 1}", position[c])

    values = wide.to_numpy(dtype=float, copy=True)
    for i in range(1, len(values)):
        missing = np.isnan(values[i])
        if missing.any():
            values[i, missing] = values[i - 1, source[missing]]
    return pd.DataFrame(values, index=wide.index, columns=wide.columns).bfill()
