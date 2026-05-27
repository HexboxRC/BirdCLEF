# %% [markdown]
# # BirdCLEF+ 2026 Inference Template
#
# Attach:
# - official competition data
# - a dataset containing this repo's `src`, `configs`, `infer.py`, and checkpoints
#
# This script writes `/kaggle/working/submission.csv`.

# %%
from pathlib import Path
import shutil
import sys

WORK = Path("/kaggle/working")
DATA_ROOT = Path("/kaggle/input/birdclef-2026")

# Change this to the attached dataset that contains the project files/checkpoints.
PROJECT_INPUT = Path("/kaggle/input/birdclef2026-code-and-checkpoints")
PROJECT_WORK = WORK / "BirdCLEF"

if PROJECT_INPUT.exists() and not PROJECT_WORK.exists():
    shutil.copytree(PROJECT_INPUT, PROJECT_WORK)

sys.path.insert(0, str(PROJECT_WORK))

# %%
from src.config import load_config, merge_overrides
from src.engine.submission import create_submission

cfg_path = PROJECT_WORK / "configs" / "main_panns.yaml"
cfg = load_config(cfg_path)

checkpoint_paths = sorted((PROJECT_WORK / "checkpoints" / "main_panns").glob("fold_*.pt"))
if not checkpoint_paths:
    # Fallback if checkpoints are stored flat in the attached dataset.
    checkpoint_paths = sorted(PROJECT_WORK.glob("*.pt"))

cfg = merge_overrides(
    cfg,
    [
        f"paths.data_root={DATA_ROOT}",
        "infer.device=cpu",
        "infer.batch_size=16",
        "infer.num_workers=0",
        "infer.output_path=/kaggle/working/submission.csv",
    ],
)

create_submission(cfg, checkpoint_paths=[str(p) for p in checkpoint_paths], output_path="/kaggle/working/submission.csv")

# %%
import pandas as pd

sub = pd.read_csv("/kaggle/working/submission.csv")
sub.head()

