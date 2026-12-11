"""Full model comparison: every (dataset, model, covariate set) as one ``fm-run`` subprocess.

* **Same configs as fm-run.** Each run is ``fm-run`` with ``--set`` overrides on top of
  ``configs/base.yaml < data/<dataset>.yaml < models/<model>.yaml``. The driver only adds
  ``model.covariates``, ``split.origin_stride``, ``tag`` and, if asked for, ``data.stations``,
  ``tuning.enabled`` and your own ``--set`` values.
* **Resumable.** A run counts as finished when its folder (``<stamp>_<tag>``) holds ``summary.csv`` and
  ``metrics.csv`` *and* its saved ``config.yaml`` equals the config the run would use now. Edit a YAML and the
  affected runs are redone; re-run the same command after a crash and only the missing runs are done.
* **Robust.** One failing run (e.g. out of GPU memory) does not stop the others; every run has its own log.

Logs and a ``status.csv`` go to ``<results_root>/_logs/<campaign>/``.
"""

from __future__ import annotations

import copy
import csv
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from foundation_models.config import load_config
from foundation_models.paths import PROJECT_ROOT, RESULTS_DIR

DATASETS = ["groundwater", "surface_water"]
#: cheap -> expensive, so problems show up early
MODELS = ["naive", "ridge", "lightgbm", "nhits", "timesfm", "chronos2", "tft"]
COVARIATE_SETS: dict[str, list[str]] = {
    "none": [],
    "obs": ["weather_obs"],
    "obs_fc": ["weather_obs", "weather_forecast"],
}
#: models that build engineered features (so Boruta also applies without covariates: lags, calendar);
#: the same models as ``engineered_features = True`` in models/tabular.py, listed here to avoid importing them
ENGINEERED_MODELS = {"ridge", "lightgbm"}

_STATUS_FIELDS = ["finished", "dataset", "model", "covariates", "tag", "status", "minutes", "r2_all", "run_dir", "log"]
_ENTRY = "from foundation_models.cli import run_main; run_main()"
_STAMP = r"\d{8}-\d{6}"


@dataclass(frozen=True)
class RunSpec:
    dataset: str
    model: str
    cov_name: str
    covariates: tuple[str, ...]
    tag: str


def plan_runs(
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    covsets: list[str] | None = None,
    stride: int = 1,
    tune: bool = False,
    campaign: str = "cmp",
    feature_selection: bool = False,
    val_stride: int | None = None,
) -> list[RunSpec]:
    """All runs of a campaign (default: everything). ``naive`` ignores covariates, so it only runs with ``none``.

    With ``feature_selection`` the runs that Boruta cannot change are left out: ``naive``, and the ``none``
    covariate set of the models that only use raw covariates (they would repeat the run without selection).

    ``val_stride`` (``split.val_origin_stride``, the stride of the validation origins that score tuning trials) is
    part of the tag when it differs from ``stride``."""
    specs = []
    stride_tag = f"s{stride}" + (f"_v{val_stride}" if val_stride and val_stride != stride else "")
    for dataset in datasets or DATASETS:
        for model in models or MODELS:
            for cov in covsets or list(COVARIATE_SETS):
                if model == "naive" and cov != "none":
                    continue
                if feature_selection and (model == "naive" or (cov == "none" and model not in ENGINEERED_MODELS)):
                    continue
                tag = f"{campaign}_{stride_tag}_{cov}" + ("_tuned" if tune else "") + ("_fs" if feature_selection else "")
                specs.append(RunSpec(dataset, model, cov, tuple(COVARIATE_SETS[cov]), tag))
    return specs


def overrides_for(
    spec: RunSpec, stride: int, stations: list[str] | None = None, tune: bool = False, extra: list[str] | None = None,
    feature_selection: bool = False, val_stride: int | None = None,
) -> list[str]:
    """The ``--set`` values of a run (also used to compute the config the run is expected to have)."""
    out = [f"model.covariates=[{','.join(spec.covariates)}]", f"split.origin_stride={stride}"]
    if val_stride and val_stride != stride:
        out.append(f"split.val_origin_stride={val_stride}")
    if stations:
        out.append(f"data.stations=[{','.join(stations)}]")
    if tune:
        out.append("tuning.enabled=true")
    if feature_selection:
        out.append("feature_selection.enabled=true")
    out.extend(extra or [])
    return out


def fm_run_args(spec: RunSpec, overrides: list[str], results_root: Path) -> list[str]:
    """Argument list of the ``fm-run`` call for one run."""
    return [
        "--data", spec.dataset, "--model", spec.model, "--tag", spec.tag,
        "--results-root", str(results_root), "--set", *overrides,
    ]  # fmt: skip


def _comparable(cfg: dict[str, Any], tuned: bool) -> dict[str, Any]:
    """Config minus what legitimately differs between the expected and the saved one."""
    cfg = copy.deepcopy(cfg)
    cfg.pop("tag", None)
    if cfg.get("split", {}).get("val_origin_stride") is None:
        # unset = same stride as the test origins; runs saved before the key existed lack it
        cfg.get("split", {}).pop("val_origin_stride", None)
    if not (cfg.get("feature_selection") or {}).get("enabled"):
        # a disabled selection changes nothing, so its settings (and runs saved before the section existed) are ignored
        cfg.pop("feature_selection", None)
    if tuned:  # a tuned run saves the best params in model.params
        cfg.get("model", {}).pop("params", None)
    return cfg


def find_completed(results_root: Path, spec: RunSpec, expected_cfg: dict[str, Any], tuned: bool = False) -> Path | None:
    """Newest complete run folder of ``spec`` if its saved config equals ``expected_cfg``, else ``None``."""
    base = Path(results_root) / spec.dataset / spec.model
    if not base.is_dir():
        return None
    pattern = re.compile(rf"^{_STAMP}_{re.escape(spec.tag)}$")
    for run in sorted((p for p in base.iterdir() if p.is_dir() and pattern.match(p.name)), reverse=True):
        if not ((run / "summary.csv").exists() and (run / "metrics.csv").exists()):
            continue  # crashed / still running: look at the next older one
        try:
            saved = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return None
        return run if _comparable(saved, tuned) == _comparable(expected_cfg, tuned) else None
    return None


def _r2_all(run_dir: Path | None) -> float | str:
    """Mean R2 over horizons of a finished run (``""`` if unavailable); a quick sanity number for the status table."""
    if run_dir is None:
        return ""
    try:
        summary = pd.read_csv(run_dir / "summary.csv")
        return round(float(summary.loc[summary["h"].astype(str) == "all", "r2"].iloc[0]), 4)
    except Exception:
        return ""


def _append_status(path: Path, row: dict[str, Any]) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_STATUS_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def run_campaign(
    specs: list[RunSpec],
    results_root: Path = RESULTS_DIR,
    stride: int = 1,
    stations: list[str] | None = None,
    tune: bool = False,
    campaign: str = "cmp",
    extra: list[str] | None = None,
    force: bool = False,
    stop_on_error: bool = False,
    dry_run: bool = False,
    feature_selection: bool = False,
    val_stride: int | None = None,
) -> list[dict[str, Any]]:
    """Run (or skip) every spec in order; return one status row per spec."""
    results_root = Path(results_root)
    log_dir = results_root / "_logs" / campaign
    status_file = log_dir / "status.csv"
    if not dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    rows: list[dict[str, Any]] = []

    for i, spec in enumerate(specs, 1):
        overrides = overrides_for(spec, stride, stations, tune, extra, feature_selection, val_stride)
        expected = load_config(spec.dataset, spec.model, overrides)
        done = None if force else find_completed(results_root, spec, expected, tune)
        args = fm_run_args(spec, overrides, results_root)
        label = f"[{i}/{len(specs)}] {spec.dataset}/{spec.model}/{spec.cov_name}"
        log = log_dir / f"{spec.dataset}_{spec.model}_{spec.cov_name}.log"
        row: dict[str, Any] = {
            "finished": datetime.now().isoformat(timespec="seconds"), "dataset": spec.dataset, "model": spec.model,
            "covariates": spec.cov_name, "tag": spec.tag, "status": "", "minutes": "", "r2_all": "",
            "run_dir": "", "log": str(log),
        }  # fmt: skip

        if dry_run:
            row["status"] = "would-skip" if done else "would-run"
            print(f"{label}: {row['status']}" + (f" ({done.name})" if done else ""))
            print(f"    fm-run {shlex.join(args)}")
        elif done:
            row.update(status="skipped", run_dir=str(done), r2_all=_r2_all(done))
            print(f"{label}: already done ({done.name}), skipping")
            _append_status(status_file, row)
        else:
            print(f"{label}: running ... (log: {log})", flush=True)
            start = time.time()
            try:
                with open(log, "w", encoding="utf-8") as fh:
                    proc = subprocess.run(
                        [sys.executable, "-c", _ENTRY, *args],
                        cwd=PROJECT_ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env,
                    )  # fmt: skip
                row["status"] = "done" if proc.returncode == 0 else f"failed (exit {proc.returncode})"
            except KeyboardInterrupt:
                row["status"] = "interrupted"
            row["minutes"] = round((time.time() - start) / 60, 1)
            run_dir = find_completed(results_root, spec, expected, tune) if row["status"] == "done" else None
            row.update(run_dir=str(run_dir or ""), r2_all=_r2_all(run_dir), finished=datetime.now().isoformat(timespec="seconds"))
            print(f"{label}: {row['status']} in {row['minutes']} min" + (f", R2(all)={row['r2_all']}" if row["r2_all"] != "" else ""), flush=True)
            _append_status(status_file, row)

        rows.append(row)
        if row["status"] == "interrupted" or (stop_on_error and row["status"].startswith("failed")):
            break

    if rows and not dry_run:
        table = pd.DataFrame(rows)[["dataset", "model", "covariates", "status", "minutes", "r2_all"]]
        print(f"\nCampaign '{campaign}' summary (status.csv: {status_file})\n{table.to_string(index=False)}")
    return rows
