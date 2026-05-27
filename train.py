from __future__ import annotations

import argparse

from src.config import load_config, merge_overrides
from src.engine.trainer import prepare_folds, train_cv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BirdCLEF+ 2026 models")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--fold", type=int, action="append", help="Fold(s) to train. Repeat for multiple.")
    parser.add_argument("--prepare-folds", action="store_true", help="Only create folds.csv and exit")
    parser.add_argument("--override", action="append", default=[], help="Override config key=value")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = merge_overrides(load_config(args.config), args.override)
    if args.prepare_folds:
        path = prepare_folds(cfg)
        print(f"Wrote folds to {path}")
        return
    train_cv(cfg, folds=args.fold)


if __name__ == "__main__":
    main()

