"""Result figures. Every function takes the tidy frame from ``reporting.latest_runs``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def plot_metric_by_horizon(runs: pd.DataFrame, dataset: str, metric: str, out_path: Path) -> Path:
    """Station-averaged ``metric`` vs forecast horizon, one line per (model, covariates)."""
    data = runs[(runs["dataset"] == dataset) & (runs["h"].astype(str) != "all")].copy()
    data["h"] = data["h"].astype(int)
    avg = data.groupby(["model", "covariates", "h"])[metric].mean().reset_index()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (model, cov), g in avg.groupby(["model", "covariates"]):
        ax.plot(g["h"], g[metric], marker="o", label=f"{model} [{cov}]")
    ax.set_xlabel("forecast horizon (days)")
    ax.set_ylabel(metric)
    ax.set_xticks(sorted(avg["h"].unique()))
    ax.set_title(f"{dataset}: {metric} by horizon (mean over stations)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
