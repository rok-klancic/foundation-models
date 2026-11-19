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
