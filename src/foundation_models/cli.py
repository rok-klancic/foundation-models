"""Command-line entry points (registered in pyproject ``[project.scripts]``)."""

from __future__ import annotations

import argparse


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
    parser.add_argument("--tag", default="", help="suffix for the run folder name")
    parser.add_argument(
        "--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE",
        help="config overrides, e.g. model.covariates=[weather_obs] split.test_len=180",
    )
    args = parser.parse_args(argv)

    overrides = list(args.overrides)
    if args.stations:
        overrides.append(f"data.stations=[{','.join(args.stations)}]")
    if args.tune:
        overrides.append("tuning.enabled=true")
    if args.tag:
        overrides.append(f"tag={args.tag}")
    run_experiment(args.data, args.model, overrides)


def report_main(argv: list[str] | None = None) -> None:
    """``fm-report [--metric r2]``: tables + figures from the latest run of every configuration."""
    from foundation_models.reporting import build_report

    parser = argparse.ArgumentParser(prog="fm-report", description="Aggregate results/ into reports/.")
    parser.add_argument("--metric", default="r2", choices=["r2", "mae", "rmse"])
    args = parser.parse_args(argv)
    for path in build_report(args.metric):
        print(f"wrote {path}")
