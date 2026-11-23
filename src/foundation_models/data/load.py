"""Reading processed datasets."""

from __future__ import annotations

import pandas as pd

from foundation_models.data.forecasts import FORECAST_PREFIX
from foundation_models.data.weather import WEATHER_FEATURES
from foundation_models.paths import processed_path

KEY_COLUMNS = ["unique_id", "ds", "y", "y_observed"]


def load_dataset(dataset: str, stations: list | str | None = "all") -> pd.DataFrame:
    """Load ``data/processed/<dataset>.parquet``: long format, sorted by (unique_id, ds).

    Columns: ``unique_id`` (str station id), ``ds`` (daily date), ``y`` (target, gap-filled causally),
    ``y_observed`` (False on filled days; those are not scored), the observed weather features, and the weather-forecast columns ``fc_<var>_h<lead>``.
    ``stations`` is ``"all"``/``None`` or a list of station ids (ints or strings).
    """
    path = processed_path(dataset)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build it with `fm-data build --dataset {dataset}`.")
    df = pd.read_parquet(path)
    if "y_observed" not in df.columns:
        raise ValueError(
            f"{path} has no `y_observed` column (built with an older pipeline). "
            f"Rebuild it with `fm-data build --dataset {dataset}`."
        )
    if stations not in (None, "all"):
        wanted = {str(s) for s in stations}
        missing = wanted - set(df["unique_id"].unique())
        if missing:
            raise ValueError(f"Stations not in dataset {dataset!r}: {sorted(missing)}")
        df = df[df["unique_id"].isin(wanted)]
    return df.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def covariate_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    """Named covariate groups present in a processed frame.

    * ``weather_obs``: observed weather, known only up to the forecast origin (past covariates)
    * ``weather_forecast``: weather forecasts issued at the origin for the next days, columns
      ``fc_<var>_h<lead>`` (lead 0 = today ... 5 = in five days)
    """
    return {
        "weather_obs": [c for c in WEATHER_FEATURES if c in df.columns],
        "weather_forecast": [c for c in df.columns if c.startswith(FORECAST_PREFIX)],
    }
