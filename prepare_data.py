from __future__ import annotations

import argparse
import subprocess
import zipfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and unpack BirdCLEF+ 2026 Kaggle data")
    parser.add_argument("--competition", default="birdclef-2026", help="Kaggle competition slug")
    parser.add_argument("--output", default="data/birdclef-2026", help="Destination directory")
    parser.add_argument("--force", action="store_true", help="Re-download even if zip exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / f"{args.competition}.zip"
    if args.force or not zip_path.exists():
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", args.competition, "-p", str(out)],
            check=True,
        )
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out)
    print(f"Data ready under {out}")


if __name__ == "__main__":
    main()

