from __future__ import annotations

import argparse

from src.config import load_config, merge_overrides
from src.engine.submission import create_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BirdCLEF+ 2026 inference and write submission.csv")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", action="append", help="Checkpoint path. Repeat for ensembles.")
    parser.add_argument("--output", default=None, help="Submission CSV path")
    parser.add_argument("--override", action="append", default=[], help="Override config key=value")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = merge_overrides(load_config(args.config), args.override)
    path = create_submission(cfg, checkpoint_paths=args.checkpoint, output_path=args.output)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

