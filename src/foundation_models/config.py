"""YAML configuration loading.

An experiment config is the deep-merge of, in increasing priority:
``configs/base.yaml`` < ``configs/data/<dataset>.yaml`` < ``configs/models/<model>.yaml``
< command-line ``--set key.sub=value`` overrides.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from foundation_models.paths import CONFIGS_DIR


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (dicts merge, everything else replaces)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    """Turn ``["training.max_steps=100", "data.stations=[1,2]"]`` into a nested dict.

    Values are parsed with YAML, so ints, floats, bools, null and lists work as expected.
    """
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"Override must look like key=value, got: {pair!r}")
        key, raw = pair.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def load_config(
    dataset: str,
    model: str,
    overrides: list[str] | None = None,
    configs_dir: Path = CONFIGS_DIR,
) -> dict[str, Any]:
    """Build the full experiment config for a (dataset, model) pair."""
    cfg = _read_yaml(configs_dir / "base.yaml")
    cfg = deep_merge(cfg, {"data": _read_yaml(configs_dir / "data" / f"{dataset}.yaml")})
    cfg = deep_merge(cfg, {"model": _read_yaml(configs_dir / "models" / f"{model}.yaml")})
    cfg = deep_merge(cfg, parse_overrides(overrides))
    cfg["dataset"] = dataset
    cfg["model_name"] = model
    return cfg


def load_data_config(dataset: str, configs_dir: Path = CONFIGS_DIR) -> dict[str, Any]:
    """Data-only config (``configs/data/<dataset>.yaml``), used by the data pipeline."""
    return _read_yaml(configs_dir / "data" / f"{dataset}.yaml")
