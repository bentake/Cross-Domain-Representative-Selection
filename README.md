# XSSR: Cross-Domain Representative Selection

A cross-domain active learning pipeline for medical image segmentation. Instead of labeling all available target-domain data, XSSR intelligently selects a small, maximally informative subset — then trains a segmentation model on only those samples while matching or beating a model trained on the full dataset.

The core idea: use a self-supervised encoder (Masked Autoencoder) trained on labeled source-domain images to embed both domains into a shared feature space, then greedily select target samples that are **dense** (representative), **diverse** (spread across the target distribution), and optionally **novel** (different from source).

---

## Method Overview

```
Source domain (labeled)          Target domain (unlabeled)
        │                                  │
        └──────► Train MAE ◄───────────────┘
                     │
                     ▼
              Embed both domains
              (256-dim vectors)
                     │
                     ▼
         Greedy sample selection
         Score = 0.3 × Density
               + 0.7 × (α · Novelty + (1-α) · Diversity)
                     │
                     ▼
          Label only selected samples
                     │
                     ▼
          Train U-Net segmentation model
```

**Scoring components:**

| Component | Definition | Purpose |
|-----------|-----------|---------|
| **Density** | −mean distance to k nearest neighbors | Prefer samples from dense (representative) target regions |
| **Diversity** | Distance to nearest already-selected sample | Spread selections across the target distribution |
| **Novelty** | Distance to nearest source sample | Prefer samples most unlike the source (largest domain shift) |

**Auto-α:** Tested across 8 candidate values (0.0–1.0) using a probe set; the α that minimizes mean coverage distance of the target distribution is chosen automatically.

**Auto-k:** Defaults to 20% of target set size, clamped to `[min_k, max_k]`.

---

## Datasets

| Dataset | Modality | Source | Target Train | Target Test | Task |
|---------|----------|--------|-------------|------------|------|
| Chest X-ray | Grayscale | Montgomery (138) | China (453) | China (113) | Lung segmentation |
| RIGA+ | RGB | BinRushed+Magrabia (290) | MESSIDOR (362) | MESSIDOR (92) | Optic disc segmentation |
| Prostate MRI | Grayscale | RUNMC (421 slices) | 5 sites (1159 slices) | 5 sites (287 slices) | Prostate segmentation |

**Prostate MRI — per-site evaluation:**

| Site | Institution | Scanner | Field | Domain Shift |
|------|-------------|---------|-------|-------------|
| BMC | Boston Medical Center | Philips | 1.5T | Medium |
| I2CVB | HCRUDB | Siemens | 3T | Small |
| UCL | UCL London | Siemens | 1.5+3T | Medium |
| HK | Hong Kong | Siemens | 1.5T | Small |
| BIDMC | BIDMC | GE | 3T | Large |

**Data sources:**
- [Chest X-ray (Kaggle)](https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels)
- [RIGA+ (Zenodo)](https://zenodo.org/records/6325549)
- [Prostate MRI — Multi-site SAML](https://liuquande.github.io/SAML/)

---

## Project Structure

```
XSSR/
├── run_experiment.py              # Full 9-step pipeline: Chest X-ray
├── run_experiment_riga.py         # Full 9-step pipeline: RIGA+
├── run_experiment_prostate.py     # Full 9-step pipeline: Prostate MRI
├── run_comparison.py              # Benchmark XSSR vs CoreSet vs Random
├── visualization.py               # Step-by-step plots: Chest X-ray
├── visualization_riga.py          # Step-by-step plots: RIGA+
├── visualization_prostate.py      # Step-by-step plots: Prostate MRI
├── test_gpu.py                    # GPU check
├── requirements.txt
│
├── scripts/
│   └── train_xssr.py              # Unified CLI (subcommands: mae/embed/select/seg/eval/tsne)
│
├── xssr/                          # Core library
│   ├── data/
│   │   └── mri_dataset.py         # MRISliceDataset (grayscale + RGB, MAE/seg/embed modes)
│   ├── mae/
│   │   ├── model.py               # SimpleMAE — CNN encoder-decoder
│   │   └── train_mae.py           # MAE training + embedding generation
│   ├── selection/
│   │   ├── greedy_selection.py    # Core algorithm: scoring, auto-α, auto-k, greedy loop
│   │   └── comparison.py          # Baseline methods: CoreSet, Random
│   ├── segmentation/
│   │   ├── unet.py                # U-Net (3-level, skip connections)
│   │   └── train.py               # Segmentation training
│   ├── eval/
│   │   ├── metrics.py             # dice_coefficient()
│   │   └── evaluate.py            # evaluate_seg() — eval + JSON result saving
│   └── visualize/
│       └── tsne.py                # plot_tsne() — 2D domain shift visualization
│
├── data/                          # Chest X-ray
│   ├── source/                    #   138 Montgomery images
│   ├── source_masks/              #   138 masks
│   ├── train/                     #   453 China images
│   ├── train_masks/               #   453 masks
│   ├── test/                      #   113 China images
│   └── test_masks/                #   113 masks
│
├── data_riga/                     # RIGA+
│   ├── source/                    #   290 BinRushed+Magrabia images
│   ├── source_masks/
│   ├── train/                     #   362 MESSIDOR images
│   ├── train_masks/
│   ├── test/                      #    92 MESSIDOR images
│   └── test_masks/
│
├── data_prostate/                 # Prostate MRI
│   ├── source/                    #   421 RUNMC slices
│   ├── source_masks/
│   ├── train/                     #  1159 slices (5 target sites combined)
│   ├── train_masks/
│   ├── test/                      #   287 slices
│   ├── test_masks/
│   └── per_site/                  #   Per-site splits for site-level evaluation
│       ├── BMC/                   #   308 train, 76 test
│       ├── I2CVB/                 #   375 train, 93 test
│       ├── UCL/                   #   140 train, 35 test
│       ├── HK/                    #   127 train, 31 test
│       └── BIDMC/                 #   209 train, 52 test
│
├── outputs/                       # Chest X-ray outputs (auto-created)
├── outputs_riga/                  # RIGA+ outputs
├── outputs_prostate/              # Prostate MRI outputs
└── reports/                       # Results + visualizations
```

---

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate         # Windows

# PyTorch with CUDA 12.4 (adjust if using CPU or different CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Other dependencies
pip install numpy scipy scikit-learn matplotlib pillow tqdm

# Verify GPU
python test_gpu.py
```

> **Note:** The prostate MRI data requires converting NIfTI volumes to PNG slices before running the pipeline. Prepare the data externally and place the PNG slices in `data_prostate/` following the structure above.

---

## Running Experiments

### Full Pipeline (Recommended)

Each pipeline script runs all 9 steps end-to-end:

```bash
python run_experiment.py              # Chest X-ray (grayscale)
python run_experiment_riga.py         # RIGA+ (RGB)
python run_experiment_prostate.py     # Prostate MRI (grayscale, + per-site eval)
```

To skip already-computed steps (e.g., reuse saved MAE and embeddings):

```bash
python run_experiment.py --skip_to 4    # Skip steps 1-3, resume from selection
python run_experiment.py --skip_to 5    # Skip steps 1-4, resume from segmentation training
```

### Pipeline Steps

| Step | Description |
|------|------------|
| 1 | **Train MAE** on source domain images (self-supervised, no labels) |
| 2 | **Generate embeddings** for source and target images → 256-dim vectors |
| 3 | **Visualize domain shift** via t-SNE |
| 4 | **Greedy sample selection** using Density + Diversity + Novelty scoring |
| 5 | **Train XSSR U-Net** on selected subset only |
| 6 | **Train Baseline U-Net** on ALL target training images (upper bound) |
| 7 | **Train Random Baselines** (same k samples, random selection, 3 seeds) |
| 8 | **Evaluate** all models on the held-out test set (Dice coefficient) |
| 9 | **Save results** to JSON + append row to `results_history.csv` |

### Method Comparison

After running the main pipeline for a dataset, compare XSSR against CoreSet and Random:

```bash
python run_comparison.py --dataset xray       # Chest X-ray only
python run_comparison.py --dataset riga       # RIGA+ only
python run_comparison.py --dataset prostate   # Prostate MRI only
python run_comparison.py --dataset all        # All three datasets
```

To add a new selection method to the comparison, implement a function with signature `(target_embs, source_embs, k) -> List[int]` in `xssr/selection/comparison.py`, then register it in the `METHODS` list in `run_comparison.py`.

### Visualizations

Generate step-by-step diagnostic figures:

```bash
python visualization.py            # → reports/steps/step{0-8}_*.png
python visualization_riga.py       # → reports/steps_riga/
python visualization_prostate.py   # → reports/steps_prostate/
```

These reload trained models from disk and recompute results, so they can be run after the pipeline without re-training.

---

## Low-Level CLI

Each pipeline step can also be run individually via `scripts/train_xssr.py`:

```bash
# Step 1: Train MAE
python scripts/train_xssr.py mae \
  --source_dir data/source \
  --out_dir outputs/mae \
  --epochs 100 --in_channels 1

# Step 2: Generate embeddings
python scripts/train_xssr.py embed \
  --source_dir data/source \
  --target_dir data/train \
  --mae_ckpt outputs/mae/mae_encoder.pt \
  --out_dir outputs/embeddings \
  --in_channels 1

# Step 3: t-SNE visualization
python scripts/train_xssr.py tsne \
  --emb_source outputs/embeddings/source.npy \
  --emb_target outputs/embeddings/target.npy \
  --out_png outputs/viz/domain_shift.png

# Step 4: Sample selection (auto-α, auto-k)
python scripts/train_xssr.py select \
  --emb_source outputs/embeddings/source.npy \
  --emb_target outputs/embeddings/target.npy \
  --auto_alpha --auto_k \
  --density_weight 0.3 --density_k 5 \
  --max_k 100 --min_k 10 \
  --out_path outputs/selection/selected.json

# Step 5: Train segmentation model
python scripts/train_xssr.py seg \
  --images_dir data/train \
  --masks_dir data/train_masks \
  --indices outputs/selection/selected.json \
  --out_dir outputs/seg \
  --epochs 100 --in_channels 1

# Step 6: Evaluate
python scripts/train_xssr.py eval \
  --images_dir data/test \
  --masks_dir data/test_masks \
  --seg_ckpt outputs/seg/unet.pt \
  --indices outputs/test_indices.json \
  --in_channels 1 \
  --results_path outputs/seg/eval_results.json
```

**Key CLI flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--in_channels` | `1` | `1` = grayscale, `3` = RGB |
| `--auto_alpha` | off | Data-driven α selection (recommended) |
| `--auto_k` | off | Set k = 20% of target set size |
| `--budget_pct` | — | Override auto-k: select exactly N% of target |
| `--k` | — | Override auto-k: select exactly k samples |
| `--density_weight` | `0.3` | Weight of Density term in scoring |
| `--density_k` | `5` | k for density kNN estimation |

---

## Outputs

| Path | Contents |
|------|---------|
| `outputs/mae/mae.pt` | Full MAE checkpoint |
| `outputs/mae/mae_encoder.pt` | Encoder-only checkpoint |
| `outputs/embeddings/source.npy` | Source embeddings (N × 256) |
| `outputs/embeddings/target.npy` | Target embeddings (N × 256) |
| `outputs/selection/selected.json` | Selected indices + alpha + density_weight + n_selected |
| `outputs/seg/unet.pt` | XSSR segmentation model |
| `outputs/baseline/unet.pt` | Baseline segmentation model (all training data) |
| `outputs/random_baseline/run{0,1,2}/unet.pt` | Random baseline models |
| `reports/results_xray.json` | Latest X-ray results |
| `reports/results_riga.json` | Latest RIGA+ results |
| `reports/results_prostate.json` | Latest prostate results (combined + per-site) |
| `reports/results_history.csv` | All runs appended |
| `reports/steps/*.png` | Step-by-step visualization figures |
| `reports/comparison_*.json` | Method comparison results |

---

## Architecture Details

### SimpleMAE (`xssr/mae/model.py`)

A lightweight CNN encoder-decoder for self-supervised pre-training.

- **Encoder:** 4 strided `Conv2d` layers: `in_channels → 32 → 64 → 128 → 256`
- **Decoder:** 4 `ConvTranspose2d` layers mirroring the encoder
- **Embed:** `encoder(x)` + global average pooling → 256-dim flat vector
- **Training:** L1 reconstruction loss on randomly masked images (50% mask ratio)
- **Embedding:** Full images (mask ratio = 0.0) are passed through the encoder only

### U-Net (`xssr/segmentation/unet.py`)

Standard 3-level encoder-decoder with skip connections.

- **Base channels:** 32, 64, 128 (bottleneck 256)
- **Blocks:** `DoubleConv` — Conv → BN → ReLU → Conv → BN → ReLU
- **Output:** 1×1 conv + sigmoid → binary segmentation mask
- **Loss:** Binary cross-entropy; best checkpoint saved per epoch

---

## Dependencies

```
torch, torchvision    — deep learning (CUDA 12.4)
numpy, scipy          — numerical computing, cdist
scikit-learn          — TSNE
pillow                — image I/O
matplotlib            — visualization
tqdm                  — progress bars
```
