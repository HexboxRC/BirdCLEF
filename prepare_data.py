from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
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
        if importlib.util.find_spec("kaggle") is None:
            raise SystemExit(
                "Kaggle CLI is not available in this Python environment. "
                f"Install it with:\n  {sys.executable} -m pip install kaggle"
            )
        cmd = [
            sys.executable,
            "-m",
            "kaggle",
            "competitions",
            "download",
            "-c",
            args.competition,
            "-p",
            str(out),
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(
                "Kaggle download failed. If the message above asks for credentials, run:\n"
                f"  {sys.executable} -m kaggle auth login\n\n"
                "Then rerun this script."
            ) from exc
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out)
    print(f"Data ready under {out}")


if __name__ == "__main__":
    main()
