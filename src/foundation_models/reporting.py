"""Aggregate run folders into comparison tables and figures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from foundation_models.paths import REPORTS_DIR, RESULTS_DIR
from foundation_models.results import collect_results
from foundation_models.visualization.plots import plot_metric_by_horizon


def _run_info(root: Path) -> pd.DataFrame:
    rows = []
    for cfg_file in sorted(Path(root).glob("*/*/*/config.yaml")):
        run_dir = cfg_file.parent
        cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        selection = cfg.get("feature_selection") or {}
        rows.append(
            {
                "dataset": run_dir.parents[1].name,
                "model": run_dir.parent.name,
                "run": run_dir.name,
                "covariates": "+".join(cfg["model"].get("covariates") or []) or "none",
                "tuned": bool(cfg.get("tuning", {}).get("enabled", False)),
                "feature_selection": bool(selection.get("enabled", False)),
                # which method (runs saved before FASTENER existed have no ``method`` key: they used Boruta)
                "fs_method": selection.get("method", "boruta_shap") if selection.get("enabled") else "none",
            }
        )
    return pd.DataFrame(rows)


def latest_runs(root: Path = RESULTS_DIR) -> pd.DataFrame:
    """Per-station metrics of the most recent run for each (dataset, model, covariates, tuned, feature_selection,
    fs_method), so Boruta and FASTENER runs are kept apart."""
    metrics = collect_results(root)
    if metrics.empty:
        return metrics
    merged = metrics.merge(_run_info(root), on=["dataset", "model", "run"])
    key = ["dataset", "model", "covariates", "tuned", "feature_selection", "fs_method"]
    newest = merged.groupby(key)["run"].transform("max")
    return merged[merged["run"] == newest].reset_index(drop=True)


def horizon_table(runs: pd.DataFrame, dataset: str, metric: str) -> pd.DataFrame:
    """Rows = (model, covariates, tuned, feature_selection, fs_method); columns = horizon 1..H and ``all``."""
    data = runs[runs["dataset"] == dataset]
    wide = data.pivot_table(
        index=["model", "covariates", "tuned", "feature_selection", "fs_method"],
        columns="h", values=metric, aggfunc="mean",
    )
    wide.columns = [f"h{c}" for c in wide.columns]
    wide["all"] = wide.mean(axis=1)
    return wide.sort_values("all", ascending=False).round(4).reset_index()


def build_report(metric: str = "r2", root: Path = RESULTS_DIR, out_dir: Path = REPORTS_DIR) -> list[Path]:
    runs = latest_runs(root)
    if runs.empty:
        print("No runs found in results/. Run `fm-run` first.")
        return []
    written = []
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    runs.to_csv(tables / "all_runs_per_station.csv", index=False)
    written.append(tables / "all_runs_per_station.csv")
    for dataset in sorted(runs["dataset"].unique()):
        table = horizon_table(runs, dataset, metric)
        path = tables / f"{metric}_by_horizon_{dataset}.csv"
        table.to_csv(path, index=False)
        print(f"\n{dataset} ({metric}, mean over stations)\n{table.to_string(index=False)}")
        written.append(path)
        written.append(plot_metric_by_horizon(runs, dataset, metric, out_dir / "figures" / f"{metric}_by_horizon_{dataset}.pdf"))
    return written
