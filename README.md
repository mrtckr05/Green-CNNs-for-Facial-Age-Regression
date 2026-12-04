# Green CNNs for Image Regression: age estimation on UTKFace

CSE655 Deep Learning term project (Gebze Technical University, Fall 2026).
A small CNN designed and trained **from scratch** (280,433 parameters) is compared with two
ImageNet-fine-tuned standard models (ResNet-18, MobileNetV3-Large) on **test MAE vs. measured CO₂**.
Every run, including failed ones, was measured with [CodeCarbon](https://codecarbon.io).

> ### ▶ [Live showcase page](https://mrtckr05.github.io/Green-CNNs-for-Facial-Age-Regression/)
> Full results with interactive charts: error vs. CO₂ Pareto plot, layer table, ablations, footprint breakdown.
> (Same content as [`index.html`](index.html), served by GitHub Pages.)

## Results at a glance (test set, 1,500 images)

| model | params | MFLOPs/img | test MAE (years) | RMSE | R² | config CO₂ (kg) | model size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean baseline | 0 | 0 | 15.33 | 19.80 | 0.000 | – | – |
| ResNet-18 (ImageNet ft, 128 px) | 11,177,025 | 1184.4 | **5.924** | 8.21 | 0.828 | 0.0029 | 42.7 MB |
| Own CNN, avg-pool, 96 px | 280,433 | 201.4 | 5.952 | 8.47 | 0.817 | 0.0070 | 1.1 MB |
| **Own CNN, max-pool, 64 px (final)** | 280,433 | 89.5 | **6.036** | 8.57 | 0.813 | 0.0034 | 1.1 MB |
| Own CNN, avg-pool, 64 px | 280,433 | 89.5 | 6.061 | 8.62 | 0.810 | 0.0029 | 1.1 MB |
| Own CNN, avg-pool, 128 px | 280,433 | 358.1 | 6.082 | 8.63 | 0.810 | 0.0131 | 1.1 MB |
| MobileNetV3-Large (ImageNet ft, 128 px) | 4,203,313 | 144.3 | 7.003 | 9.55 | 0.767 | 0.0046 | 16.2 MB |

*Config CO₂* = training + test inference + latency run of that configuration (from `logs/emissions.csv`).
Hardware: AMD Ryzen 5 5600 + NVIDIA RTX 3070, Windows 11, Turkey grid (0.4646 kg CO₂eq/kWh, CodeCarbon offline mode).

**Acceptance criterion** (from the project spec):
`MAE_own ≤ min(1.15 × MAE_best, 0.6 × MAE_mean) = min(1.15 × 5.924, 0.6 × 15.328) = 6.813`.
The final own model reaches **6.036 → accepted**. It was selected on the **validation** set only
(best val MAE 6.077 among the own-CNN configurations); the test set was evaluated once per final model.

**Whole-project footprint:** 25 measured runs, 0.0760 kWh, **0.0353 kg CO₂eq**
(plus 9 later layer-verification runs, 0.00025 kg, and one killed run that could not be measured, est. ~0.0002 kg; see `logs/runs.csv`).

Full table: [`results/final_table.md`](results/final_table.md) · Pareto plot: [`results/pareto_mae_vs_co2.png`](results/pareto_mae_vs_co2.png)

---

## Repository layout

```
src/            all code (every script imports src/config.py)
  config.py         paths, seed 42, subset size, split hashes, CodeCarbon country
  carbon.py         CodeCarbon wrapper: every run is tracked, failed runs are logged too
  data_prep.py      parse + clean UTKFace, stratified 10k subset, 70/15/15 split
  cache_images.py   decode + resize images ONCE to data/cache/utk_<size>.npz
  baseline.py       mean / median constant predictors
  owncnn.py         own CNN (+ prints its per-layer table)
  layer_calc.py     hand formulas for shape / params / MACs / receptive field
  verify_layers.py  checks the hand table against the real PyTorch model
  standard_models.py, train_standard.py   ResNet-18 / MobileNetV3-L fine-tuning
  train_owncnn.py   own CNN training (resolution + pooling ablations)
  engine.py, datasets.py, metrics.py      shared training loop, data loading, metrics
  evaluate_final.py one-time test evaluation + latency + inference energy
  final_report.py   results/final_table.{md,csv} + Pareto plot
  report_figures.py validation curves + per-age-group error figure
splits/         the fixed split (train/val/test.csv) + split_summary.json with SHA-256 hashes
results/        metrics JSON, training histories, test predictions, tables, figures
logs/           emissions.csv (CodeCarbon, every run), runs.csv (run status), console logs
checkpoints/    final weights of the own CNN (4 configurations, 1.1 MB each)
index.html      showcase page
```

`data/` (images and caches) is **not** in the repository; see step 2.

---

## How to reproduce every number

All commands are run from the repository root. The original runs used Python 3.12 on Windows 11
with an RTX 3070. On that machine `py -3.12` was used instead of `python`; any Python 3.12
with a CUDA build of PyTorch works the same way (CPU also works, just slower).

### 1. Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate

# install PyTorch FIRST, matching your CUDA version (selector on pytorch.org), e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

CodeCarbon 3.3.2 was used for all measurements.

### 2. Dataset (UTKFace, not included)

Download the **"Aligned & Cropped Faces"** version of UTKFace (`UTKFace.tar.gz`, 23,708 JPEGs) from the
[official page](https://susanqq.github.io/UTKFace/) or a mirror such as Kaggle `jangedoo/utkface-new`,
and extract it so the images are in `data/UTKFace/`:

```
data/UTKFace/1_0_0_20161219140623097.jpg.chip.jpg
...
```

Labels come from the file name (`age_gender_race_datetime.jpg.chip.jpg`). UTKFace is licensed for
**non-commercial research only**; cite Zhang, Song & Qi, *Age Progression/Regression by Conditional
Adversarial Autoencoder*, CVPR 2017. To keep the images elsewhere, set `CSE655_DATA_DIR` to the folder
that contains `UTKFace/`.

### 3. Split (already in the repo)

The fixed split is committed in `splits/`. **You do not need to recreate it.** Every training script checks
the SHA-256 of `train/val/test.csv` against `src/config.py` (`EXPECTED_SPLIT_SHA256`) and stops if they differ,
so a different split can never slip in.

To regenerate it from scratch anyway (cleaning: malformed names, MD5 duplicates, ages 1–100;
stratified subset of 10,000; 70/15/15; seed 42):

```bash
python src/data_prep.py      # overwrites splits/; hashes must equal splits/split_summary.json
```

With the same 23,708 source files it reproduces the same hashes
(23,708 raw → 531 conflicting-label duplicates, 118 duplicates, 20 ages > 100, 5 malformed removed).

### 4. Image cache + mean baseline

```bash
python src/cache_images.py --size 64
python src/cache_images.py --size 96
python src/cache_images.py --size 128
python src/baseline.py                  # mean baseline: test MAE 15.328, RMSE 19.798
```

### 5. Own CNN: layer table and its verification

```bash
python src/owncnn.py --size 64                  # per-layer shape, params, MACs, receptive field
python src/verify_layers.py --size 64 --pool avg
python src/verify_layers.py --size 96 --pool avg
python src/verify_layers.py --size 128 --pool avg
python src/verify_layers.py --size 64 --pool max
```

Expected: 280,433 parameters; 44.76 M / 100.71 M / 179.04 M MACs at 64 / 96 / 128 px; final receptive
field 140 px; `ALL CHECKS PASSED` (written to `results/layer_verification_*.md`).

### 6. Training (each run is tracked by CodeCarbon)

```bash
# standard models, ImageNet fine-tuning, 128 px, 10 epochs (1 frozen-backbone epoch)
python src/train_standard.py --model resnet18
python src/train_standard.py --model mobilenet_v3_large

# own CNN from scratch, 40 epochs: resolution ablation ...
python src/train_owncnn.py --size 64
python src/train_owncnn.py --size 96
python src/train_owncnn.py --size 128
# ... and pooling ablation (this is the final model)
python src/train_owncnn.py --size 64 --pool max
```

Each run writes `checkpoints/<run>.pt`, `results/history_<run>.csv`, `results/train_<run>.json` and a row
in `logs/emissions.csv` + `logs/runs.csv`. Re-training on other hardware gives slightly different MAE and
different energy numbers (GPU non-determinism, different power draw).

### 7. One-time test evaluation

```bash
python src/evaluate_final.py --ckpt checkpoints/std_resnet18_ft_final.pt
python src/evaluate_final.py --ckpt checkpoints/std_mobilenet_v3_large_ft_final.pt
python src/evaluate_final.py --ckpt checkpoints/owncnn_avg_64px_final.pt
python src/evaluate_final.py --ckpt checkpoints/owncnn_avg_96px_final.pt
python src/evaluate_final.py --ckpt checkpoints/owncnn_avg_128px_final.pt
python src/evaluate_final.py --ckpt checkpoints/owncnn_max_64px_final.pt
```

The test set is used **once per model**: `results/test_used/<run>.done` markers block a second look.
The markers of the original evaluation are committed, so add `--force` when you evaluate again
(this appends new rows to `results/results.csv` and `logs/emissions.csv`, so run it on a fresh clone).
Only the own-CNN weights are shipped; the ResNet-18 and MobileNetV3-L checkpoints are created by step 6.
To check the shipped own-CNN weights without any training, steps 2, 4 and the four `owncnn_*` lines above are enough.

### 8. Tables and figures

```bash
python src/final_report.py      # results/final_table.{md,csv}, results/pareto_mae_vs_co2.png
python src/report_figures.py    # results/fig_val_curves.png, results/fig_age_mae.png (+ break-even numbers)
```

These only read the logged files; they train nothing.

---

## Using the weights

```python
import sys, torch
sys.path.insert(0, "src")
from owncnn import build_owncnn

ck = torch.load("checkpoints/owncnn_max_64px_final.pt", map_location="cpu", weights_only=False)
model, _ = build_owncnn(**ck["arch"])          # pool="max", width=16, dropout=0.2
model.load_state_dict(ck["state_dict"]); model.eval()
# input: RGB 64x64, scaled to [0,1], ImageNet mean/std normalised (see src/datasets.py)
# output: standardised age -> age = out * ck["y_std"] + ck["y_mean"]
```

Checkpoints of the standard models (after step 6) load the same way with
`from standard_models import build_model; build_model(ck["model"], pretrained=False)`.

## Notes

- In `results/*.json` and `logs/console_*.txt` the `"checkpoint"` entry was rewritten from the training
  machine's absolute path to the repo-relative `checkpoints/<name>.pt`. Nothing else in these files was changed.
- `logs/console_*.txt` are UTF-16 (PowerShell `Tee-Object`).
- The data preparation and the 64/128 px caches were first run on an Apple M1 (CPU-only CodeCarbon
  estimate); all training, evaluation and the 96 px cache ran on the RTX 3070 machine.
