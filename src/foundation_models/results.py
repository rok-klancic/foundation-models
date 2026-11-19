"""Experiment run folders: ``results/<dataset>/<model>/<timestamp>[_<tag>]/``.

Each run folder holds::

    config.yaml          the fully merged config the run used
    params.json          tuned / final model parameters and timing
    metrics.csv          per (station, horizon) metrics on the test window
    summary.csv          metrics averaged over stations, per horizon
    predictions.parquet  every test prediction (unique_id, cutoff, h, ds, y_hat, y)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from foundation_models.paths import RESULTS_DIR


def new_run_dir(dataset: str, model: str, tag: str = "", root: Path = RESULTS_DIR) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{tag}" if tag else stamp
    run_dir = Path(root) / dataset / model / name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_run(
    run_dir: Path,
    cfg: dict[str, Any],
    params: dict[str, Any],
    per_station: pd.DataFrame,
    summary: pd.DataFrame,
    predictions: pd.DataFrame,
) -> None:
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    with open(run_dir / "params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, default=str)
    per_station.to_csv(run_dir / "metrics.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)
    predictions.to_parquet(run_dir / "predictions.parquet", index=False)


def collect_results(root: Path = RESULTS_DIR) -> pd.DataFrame:
    """All per-station metrics of all runs in one tidy frame.

    Adds ``dataset``, ``model``, ``run`` columns (taken from the folder structure).
    """
    frames = []
    for metrics_file in sorted(Path(root).glob("*/*/*/metrics.csv")):
        run_dir = metrics_file.parent
        df = pd.read_csv(metrics_file)
        df["dataset"], df["model"], df["run"] = (
            run_dir.parents[1].name,
            run_dir.parent.name,
            run_dir.name,
        )
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
