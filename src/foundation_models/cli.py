"""Command-line entry points (registered in pyproject ``[project.scripts]``)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from foundation_models.parallel import ENV_JOBS
from foundation_models.paths import RESULTS_DIR

#: ``feature_selection.METHODS``, repeated here so the parsers do not import pandas / joblib (a test keeps them equal)
FS_METHODS = ("boruta_shap", "fastener")


def data_main(argv: list[str] | None = None) -> None:
    """``fm-data build --dataset groundwater|surface_water|all [--regeocode]``"""
    from foundation_models.data.build import DATASETS, build_dataset

    parser = argparse.ArgumentParser(prog="fm-data", description="Build processed datasets.")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="raw SQLite/CSV -> data/processed/<dataset>.parquet")
    build.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    build.add_argument(
        "--regeocode",
        action="store_true",
        help="geocode station names with Nominatim (network) and rewrite references/ mapping",
    )
    args = parser.parse_args(argv)

    for name in DATASETS if args.dataset == "all" else [args.dataset]:
        build_dataset(name, regeocode=args.regeocode)


def run_main(argv: list[str] | None = None) -> None:
    """``fm-run --data groundwater --model ridge [--tune] [--stations 85065 85064] [--set k=v ...]``"""
    from foundation_models.models.registry import MODEL_NAMES
    from foundation_models.runner import run_experiment

    parser = argparse.ArgumentParser(prog="fm-run", description="Run one (dataset, model) experiment.")
    parser.add_argument("--data", required=True, choices=["groundwater", "surface_water"])
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--stations", nargs="+", help="station ids (default: all stations)")
    parser.add_argument("--tune", action="store_true", help="hyper-parameter search on the validation window")
    parser.add_argument("--feature-selection", action="store_true", help="Boruta feature selection (see configs/base.yaml)")
    parser.add_argument(
        "--fs-method", choices=FS_METHODS, default=None,
        help="feature selection method (implies --feature-selection): boruta_shap (default) | fastener "
        "(ridge / lightgbm only; selects per model)",
    )
    parser.add_argument("--tag", default="", help="suffix for the run folder name")
    parser.add_argument(
        "--jobs", type=int, default=None,
        help="CPU workers for the independent small fits (ridge / lightgbm per station and horizon, Boruta per "
        "horizon); default: env FM_N_JOBS, else all physical cores; 1 = serial. Results do not depend on it",
    )
    parser.add_argument(
        "--results-root", type=Path, default=RESULTS_DIR,
        help="where run folders are written (default: results/)",
    )
    parser.add_argument(
        "--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE",
        help="config overrides, e.g. model.covariates=[weather_obs] split.test_len=180",
    )
    args = parser.parse_args(argv)

    if args.jobs is not None:
        os.environ[ENV_JOBS] = str(max(1, args.jobs))
    overrides = list(args.overrides)
    if args.stations:
        overrides.append(f"data.stations=[{','.join(args.stations)}]")
    if args.tune:
        overrides.append("tuning.enabled=true")
    if args.feature_selection or args.fs_method:
        overrides.append("feature_selection.enabled=true")
    if args.fs_method:
        overrides.append(f"feature_selection.method={args.fs_method}")
    if args.tag:
        overrides.append(f"tag={args.tag}")
    run_experiment(args.data, args.model, overrides, results_root=args.results_root)


def compare_main(argv: list[str] | None = None) -> None:
    """``fm-compare [--stride 7] [--datasets ...] [--models ...] [--covariates ...] [--dry-run]``

    Runs every (dataset, model, covariate set) as an ``fm-run`` subprocess with the current YAML configs,
    skipping runs that are already finished (same config), and logs each run to its own file.
    """
    from foundation_models.compare import (
        ALL_MODELS,
        COVARIATE_SETS,
        DATASETS,
        MODELS,
        plan_runs,
        run_campaign,
    )

    parser = argparse.ArgumentParser(
        prog="fm-compare", description="Run the full model comparison (resumable; one log per run)."
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument(
        "--models", nargs="+", choices=ALL_MODELS, default=MODELS,
        help="default: every model except the fine-tuned chronos2_lora / chronos2_full (name them to run them)",
    )
    parser.add_argument(
        "--covariates", nargs="+", choices=list(COVARIATE_SETS), default=list(COVARIATE_SETS),
        help="covariate sets: none | obs (weather_obs) | obs_fc (weather_obs + weather_forecast); naive only runs 'none'",
    )
    parser.add_argument("--stations", nargs="+", help="station ids (default: all stations)")
    parser.add_argument("--stride", type=int, default=1, help="split.origin_stride, the same for every model (default 1)")
    parser.add_argument(
        "--val-stride", type=int, default=None,
        help="split.val_origin_stride: stride of the validation origins that score tuning trials "
        "(default: same as --stride); e.g. --stride 1 --val-stride 7 tunes on every 7th origin, tests on every day",
    )
    parser.add_argument("--tune", action="store_true", help="hyper-parameter search on the validation window (slow)")
    parser.add_argument(
        "--feature-selection", action="store_true",
        help="Boruta feature selection (tag suffix _fs); skips naive and the covariate-free runs of models without features",
    )
    parser.add_argument(
        "--fs-method", choices=FS_METHODS, default=None,
        help="feature selection method (implies --feature-selection): boruta_shap (default, tag _fs) | fastener "
        "(tag _fsf; only ridge and lightgbm are run, each with its own selection)",
    )
    parser.add_argument("--campaign", default="cmp", help="name; part of the run tags and of the log folder")
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE",
        help="extra config overrides applied to every run, e.g. split.test_len=180 (changes every run's config, "
        "so already finished runs are redone; to change one model, edit its configs/models/<model>.yaml)",
    )
    parser.add_argument("--force", action="store_true", help="re-run runs that are already finished")
    parser.add_argument("--stop-on-error", action="store_true", help="stop at the first failed run (runs already going finish)")
    parser.add_argument(
        "--cpu-workers", type=int, default=1,
        help="runs of naive / ridge / lightgbm active at once (default 1)",
    )
    parser.add_argument(
        "--gpu-workers", type=int, default=0,
        help="runs of nhits / tft / timesfm / chronos2 active at once, in their own lane next to the CPU one "
        "(default 0: no GPU lane, every run waits in the CPU lane in order); watch the GPU memory",
    )
    parser.add_argument(
        "--threads-per-run", type=int, default=None,
        help="threads of every child (OMP / BLAS caps and fit workers); default: the physical cores split between "
        "the active runs",
    )
    parser.add_argument("--dry-run", action="store_true", help="only print the runs and their commands")
    args = parser.parse_args(argv)

    specs = plan_runs(
        args.datasets, args.models, args.covariates, args.stride, args.tune, args.campaign,
        feature_selection=args.feature_selection, val_stride=args.val_stride, fs_method=args.fs_method,
    )
    rows = run_campaign(
        specs, args.results_root, args.stride, args.stations, args.tune, args.campaign, list(args.overrides),
        force=args.force, stop_on_error=args.stop_on_error, dry_run=args.dry_run,
        feature_selection=args.feature_selection, val_stride=args.val_stride, fs_method=args.fs_method,
        cpu_workers=args.cpu_workers, gpu_workers=args.gpu_workers, threads_per_run=args.threads_per_run,
    )
    if any(r["status"] == "interrupted" or r["status"].startswith("failed") for r in rows):
        sys.exit(1)


def report_main(argv: list[str] | None = None) -> None:
    """``fm-report [--metric r2]``: tables + figures from the latest run of every configuration."""
    from foundation_models.reporting import build_report

    parser = argparse.ArgumentParser(prog="fm-report", description="Aggregate results/ into reports/.")
    parser.add_argument("--metric", default="r2", choices=["r2", "mae", "rmse"])
    args = parser.parse_args(argv)
    for path in build_report(args.metric):
        print(f"wrote {path}")
