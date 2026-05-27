# BirdCLEF+ 2026 Pipeline

End-to-end PyTorch pipeline for BirdCLEF+ 2026: metadata loading, on-the-fly log-mel training, fold CV, deterministic soundscape inference, ensembling, and submission generation.

The current local primary metric is macro ROC-AUC, skipping classes that are undefined in a fold. mAP and per-class diagnostics are also implemented in `src/engine/metrics.py`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Expected data layout:

```text
/path/to/birdclef-2026/
  train.csv
  taxonomy.csv
  sample_submission.csv
  train_audio/
  train_soundscapes/
  train_soundscapes_labels.csv
  test_soundscapes/
```

Download with the Kaggle API:

```bash
pip install kaggle
python prepare_data.py --output data/birdclef-2026
```

For local runs, override `paths.data_root`:

```bash
python train.py --config configs/baseline_panns.yaml --prepare-folds \
  --override paths.data_root=/path/to/birdclef-2026
```

## Train

Quick smoke experiment:

```bash
python train.py --config configs/baseline_panns.yaml --fold 0 \
  --override paths.data_root=/path/to/birdclef-2026 \
  --override train.epochs=1 \
  --override train.max_train_samples=512
```

Main CV:

```bash
python train.py --config configs/main_panns.yaml \
  --override paths.data_root=/path/to/birdclef-2026
```

Checkpoints are written to `checkpoints/<experiment_name>/fold_<n>.pt`; logs are JSONL/CSV under `outputs/<experiment_name>/`.

## Inference And Submission

Single model:

```bash
python infer.py --config configs/main_panns.yaml \
  --override paths.data_root=/path/to/birdclef-2026 \
  --checkpoint checkpoints/main_panns/fold_0.pt \
  --output submission.csv
```

Ensemble multiple folds or model variants by repeating `--checkpoint`. Default ensembling is logit averaging.

```bash
python infer.py --config configs/main_panns.yaml \
  --override paths.data_root=/path/to/birdclef-2026 \
  --checkpoint checkpoints/main_panns/fold_0.pt \
  --checkpoint checkpoints/main_panns/fold_1.pt \
  --checkpoint checkpoints/main_panns/fold_2.pt \
  --override ensemble.method=logit \
  --output submission.csv
```

Supported ensemble methods: `logit`, `mean`, `geomean`, `rank`.

## Kaggle Use

1. Train locally or in a Kaggle GPU notebook.
2. Upload `src/`, `configs/`, `infer.py`, and trained checkpoint files as a Kaggle dataset.
3. In the final code notebook, attach the competition dataset and your checkpoint dataset.
4. Run inference with `paths.data_root=/kaggle/input/birdclef-2026` and checkpoint paths pointing to the attached dataset.

The template at `notebooks/kaggle_birdclef2026_template.py` is a Kaggle-ready notebook script that copies source into `/kaggle/working`, installs only if needed, and writes `/kaggle/working/submission.csv`.

## Notes For Leaderboard Iteration

- Use `main_panns.yaml` as the default stronger baseline.
- Tune `infer.window_seconds`, `infer.hop_seconds`, `infer.aggregation`, and `postprocess.smoothing_kernel` on OOF predictions before trusting public LB movement.
- Expert-labeled `train_soundscapes_labels.csv` is enabled by default because some hidden-test species may only appear there.
- The optional timm path (`model.name: timm`) supports ViT/ConvNeXt-style spectrogram image models, but the shipped robust baseline is the PANNs-style CNN.
