"""Project paths, anchored to the repository root (never to the current working directory)."""

from __future__ import annotations

import os
from pathlib import Path

# src/foundation_models/paths.py -> repo root is three levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
EXTERNAL_DIR = DATA_DIR / "external"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REFERENCES_DIR = PROJECT_ROOT / "references"
REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_DIR = PROJECT_ROOT / "results"

#: vendored FASTENER modules (flat imports, not a pip package); ``FM_FASTENER_DIR`` points to another checkout
FASTENER_DIR = Path(os.environ.get("FM_FASTENER_DIR") or PROJECT_ROOT / "third_party" / "fastener")

SQLITE_PATH = EXTERNAL_DIR / "data.db"
FORECAST_CSV_DIR = EXTERNAL_DIR / "fcast_data"


def processed_path(dataset: str) -> Path:
    """Location of the processed long-format parquet for a dataset name."""
    return PROCESSED_DIR / f"{dataset}.parquet"


#: manual station coordinates (dataset, station_id, lat, lng, note); highest priority, see data/stations.py
COORD_OVERRIDES_PATH = REFERENCES_DIR / "station_coordinates_overrides.csv"


def station_mapping_path(dataset: str) -> Path:
    """Cached station -> weather-location mapping (written once by `fm-data build --regeocode`)."""
    return REFERENCES_DIR / f"station_weather_mapping_{dataset}.csv"
