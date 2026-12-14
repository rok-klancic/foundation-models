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
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from foundation_models.paths import RESULTS_DIR


def new_run_dir(dataset: str, model: str, tag: str = "", root: Path = RESULTS_DIR, attempts: int = 10) -> Path:
    """Create ``<root>/<dataset>/<model>/<stamp>[_<tag>]``. If another process took the same second (two runs of one
    spec started together), wait for the next second instead of failing after the whole fit."""
    for attempt in range(attempts):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(root) / dataset / model / (f"{stamp}_{tag}" if tag else stamp)
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            if attempt == attempts - 1:
                raise
            time.sleep(1.0)
    raise AssertionError("unreachable")  # pragma: no cover


def update_params(run_dir: Path, extra: dict[str, Any]) -> None:
    """Add keys to a finished run's ``params.json`` (atomic replace; the metrics files are not touched)."""
    path = Path(run_dir) / "params.json"
    params = json.loads(path.read_text(encoding="utf-8"))
    params.update(extra)
    tmp = path.with_name(f"params.json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(params, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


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
