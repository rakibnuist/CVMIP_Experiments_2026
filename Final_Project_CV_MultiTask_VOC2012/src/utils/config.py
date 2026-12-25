"""Hierarchical YAML configuration loader with deep-merge support."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base`."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file, resolving an optional `_base_` parent config."""
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_rel = cfg.pop("_base_", None)
    if base_rel is not None:
        base_path = (path.parent / base_rel).resolve()
        base_cfg = load_config(base_path)
        cfg = deep_merge(base_cfg, cfg)
    return cfg
