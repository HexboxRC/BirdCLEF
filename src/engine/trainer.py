from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import get_cfg
from src.data.metadata import add_folds, load_training_metadata
from src.engine.train_loop import train_one_fold
from src.utils import ensure_dir, write_jsonl


def prepare_folds(cfg: dict) -> Path:
    data_root = Path(get_cfg(cfg, "paths.data_root", "/kaggle/input/birdclef-2026"))
    df = load_training_metadata(data_root, bool(get_cfg(cfg, "dataset.use_soundscape_labels", True)))
    df = add_folds(
        df,
        int(get_cfg(cfg, "cv.n_splits", 5)),
        int(get_cfg(cfg, "train.seed", 42)),
        str(get_cfg(cfg, "cv.strategy", "stratified")),
        get_cfg(cfg, "cv.group_col"),
    )
    out_dir = ensure_dir(Path(get_cfg(cfg, "paths.output_dir", "outputs")) / str(get_cfg(cfg, "experiment_name", "exp")))
    path = out_dir / "folds.csv"
    df[["row_index", "filename", "primary_label", "source", "fold"]].to_csv(path, index=False)
    return path


def train_cv(cfg: dict, folds: list[int] | None = None) -> list[dict[str, Any]]:
    if folds is None:
        folds = list(range(int(get_cfg(cfg, "cv.n_splits", 5))))
    results = []
    out_dir = ensure_dir(Path(get_cfg(cfg, "paths.output_dir", "outputs")) / str(get_cfg(cfg, "experiment_name", "exp")))
    for fold in folds:
        result = train_one_fold(cfg, fold)
        results.append(result)
        write_jsonl(out_dir / "cv_results.jsonl", result)
    pd.DataFrame(results).to_csv(out_dir / "cv_results.csv", index=False)
    return results

