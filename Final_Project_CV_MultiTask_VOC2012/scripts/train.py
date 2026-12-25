"""CLI entry point for training single-task and multi-task models on PASCAL VOC 2012."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.trainer import train_experiment
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PASCAL VOC 2012 detection/segmentation/multi-task model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML experiment config.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for number of training epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Optional override for random seed.")
    parser.add_argument("--name", type=str, default=None, help="Optional override for experiment_name.")
    parser.add_argument("--det-weight", type=float, default=None, help="Optional override for loss.det_weight.")
    parser.add_argument("--seg-weight", type=float, default=None, help="Optional override for loss.seg_weight.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.name is not None:
        cfg["experiment_name"] = args.name
    if args.det_weight is not None:
        cfg["loss"]["det_weight"] = args.det_weight
    if args.seg_weight is not None:
        cfg["loss"]["seg_weight"] = args.seg_weight

    train_experiment(cfg, project_root=PROJECT_ROOT, verbose=True)


if __name__ == "__main__":
    main()
