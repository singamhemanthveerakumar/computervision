# Brain Tumor SSLA — Two-Stage U-Net & Linear-Attention Transformer

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-BRISC%202025-4E6254)](https://www.kaggle.com/)
[![Task](https://img.shields.io/badge/Task-Localization%20%7C%20Segmentation%20%7C%20Classification-B55D3C)](#architecture)
[![Hardware](https://img.shields.io/badge/Training-Kaggle%20GPU%20%2B%20AMP-1F201D)](#running-on-kaggle)

End-to-end PyTorch pipeline for **joint brain tumor localization, fine-grained segmentation, and 4-class classification** (`glioma`, `meningioma`, `pituitary`, `no_tumor`) on **BRISC 2025** MRI slices.

Instead of running a heavy Vision Transformer directly over full `512×512` slices, the pipeline uses a **Stage 1 U-Net localizer** to propose a padded Region of Interest (ROI), aligns dense features into a `128×128` crop via `roi_align`, and refines both the tumor mask and diagnosis with a **Stage 2 Linear-Attention Transformer**.

---

## Architecture

```mermaid
flowchart LR
    A["MRI Slice<br/>1 × 512 × 512"] --> B["Stage 1: UNetLocalizer<br/>32→64→128→256→512"]
    B --> C["Coarse Mask Logits<br/>1 × 512 × 512"]
    B --> D["Dense Features<br/>32 × 512 × 512"]
    C --> E["mask_to_boxes<br/>pad=0.15 | TF p=0.5"]
    A --> F["Concat [img, feat]<br/>33 × 512 × 512"]
    D --> F
    E --> G["ops.roi_align<br/>33 × 128 × 128"]
    F --> G
    G --> H["Patch Embed 16×16<br/>64 tokens + CLS (dim=384)"]
    H --> I["4× Linear-Attention<br/>Transformer Blocks (h=6)"]
    I --> J["CLS Head<br/>4-Class Logits"]
    I --> K["Seg Decoder (8→128)<br/>Refined ROI Mask"]
```

### Key Design Choices
- **Feature-Preserving ROI Alignment**: Concatenates the normalized grayscale MRI (`1 ch`) with Stage 1's full-resolution decoder features (`32 ch`) before `roi_align(..., aligned=True)`, keeping boundary precision intact for Stage 2.
- **Robust Box Proposals (`mask_to_boxes`)**: Pads predicted tumor masks by `15%` (`pad_ratio=0.15`), enforces minimum area/dimensions (`min_pixels=20`, `≥ 16×16`), and falls back cleanly to a centered box `[W/4, H/4, 3W/4, 3H/4]` on empty / `no_tumor` slices.
- **Teacher Forcing with Jitter**: During training, `TF_PROB=0.5` mixes ground-truth boxes (jittered `±10%`) with detached Stage 1 predictions so Stage 2 learns to recover from imperfect localizations.
- **FP32 Linear Attention**: `MultiHeadLinearAttention` computes an `ELU(x / √d) + 1` kernel feature map inside `autocast(enabled=False)` to avoid numerical instability under mixed-precision (`float16`) training.
- **Dual-Stage Supervision**: Optimizes both the coarse full-slice mask and the refined ROI mask alongside classification:
  ```text
  L = DiceBCE(coarse, gt_mask) + 2.0 · DiceBCE(roi_pred, gt_roi_mask) + CrossEntropy(cls_logits, label)
  ```

---

## Dataset & Split Strategy (BRISC 2025)

The script automatically discovers the **BRISC 2025** folder structure under `/kaggle/input`:
- `classification_task/<train|test>/<class>/` — Images and class labels (aliases such as `notumor`, `no_tumour`, `normal`, `none`, `gl`, `me`, `pi` are normalized automatically).
- `segmentation_task/*mask*/` — Ground-truth tumor masks matched by filename stem (strips trailing `_mask` / `-mask` if present).

**Data integrity checks built in:**
- Drops duplicate image paths and excludes tumor slices missing a matching mask (aborts loudly if `>50%` fail to match).
- Assigns empty zero masks to `no_tumor` slices.
- Keeps the **official BRISC `test` split strictly untouched**.
- Carves a **stratified `15%` validation split** (`VAL_FRAC=0.15`, `SEED=42`) per class from the official `train` split and exports `train_split.csv`, `val_split.csv`, and `test_split.csv`.

---

## Training Configuration

| Setting | Value | Notes |
| --- | --- | --- |
| Image resolution | `512 × 512` grayscale | Bilinear (image), nearest-neighbor (mask) |
| Augmentation | Random horizontal flip (`p = 0.5`) | Training split only |
| Optimizer | `AdamW` | `lr = 1e-4`, `weight_decay = 1e-4` |
| LR schedule | `CosineAnnealingLR` | `T_max = 200`, `eta_min = 1e-6` |
| Epochs / Batch size | `200` / `8` | Lower `BATCH_SIZE` to `4` if CUDA OOM |
| Mixed precision | `AMP` (`float16`) | Enabled automatically on CUDA; non-finite losses skipped |
| Gradient clipping | `max_norm = 1.0` | Applied after `scaler.unscale_` |
| Teacher forcing | `TF_PROB = 0.5` | Jitter `0.1` on GT bounding boxes |
| Transformer | `dim = 384`, `heads = 6`, `depth = 4` | `8 × 8` ROI patch tokens + `CLS` token |
| Checkpointing | Auto-resume (`last.pth`) | Best model saved by val loss; milestones every `25` epochs |
| Time guard | `MAX_HOURS = 11.0` | Cleanly stops inside Kaggle's 12 h session limit |

---

## Evaluation & Outputs

On the official BRISC 2025 test set (`batch_size=1`), refined `128×128` ROI probability maps are bilinearly resized back onto the `512×512` bounding-box canvas and thresholded at `0.5`.

Metrics logged to `final_test_summary.csv` and stdout:
- `Test_Classification_Accuracy` (4-class)
- `Mean_Dice_tumor_only` & `Mean_IoU_tumor_only` (glioma, meningioma, pituitary)
- `NoTumor_FalsePositive_Rate` (fraction of `no_tumor` slices with any predicted foreground pixel)
- Full `scikit-learn` `classification_report` and `confusion_matrix`
- `8` side-by-side diagnostic PNGs (`input | ground truth | prediction`)

Everything written to `/kaggle/working/Brain_Tumor_SSLA_Results/` is archived into `Brain_Tumor_SSLA_Results.zip`:

| File | Description |
| --- | --- |
| `train_split.csv`, `val_split.csv`, `test_split.csv` | Exact reproducible dataset splits |
| `training_metrics.csv` | Per-epoch train/val loss, accuracy, and runtime |
| `final_test_summary.csv` | Final test-set classification & segmentation metrics |
| `best_pipeline_model.pth` | Checkpoint with lowest validation loss |
| `last.pth` | Full resume state (model, optimizer, scheduler, scaler, history) |
| `milestone_epoch_*.pth` | Periodic snapshots (`25, 50, ..., 200`) |
| `preview_*_true_*_pred_*.png` | Side-by-side test predictions |

---

## Running on Kaggle

1. Create a new Kaggle Notebook with **GPU** enabled (T4 / P100 recommended).
2. Attach the **BRISC 2025** dataset via **Add Input**.
3. Run:
   ```bash
   python train_brain_tumor_ssla.py
   ```
4. If the `11.0`-hour guard triggers before epoch `200`, re-run the notebook with `RESUME = True` to continue from `last.pth`.

### Local Setup

```bash
git clone https://github.com/singamhemanthveerakumar/computervision.git
cd computervision
pip install -r requirements.txt
```

> **Note:** `train_brain_tumor_ssla.py` defaults to Kaggle paths (`/kaggle/input` and `/kaggle/working`). Update `RESULTS_DIR` and the input discovery path if running locally.

---

## Results & Pretrained Checkpoints

Evaluated on the **official BRISC 2025 test split (`1,000` MRI slices)** using the best validation-loss checkpoint (`best_pipeline_model.pth`, **epoch `71`** of `200`, `10.43` hours total training on GPU).

| Metric | Value |
| --- | --- |
| **Test Classification Accuracy** | **`99.00%`** (`0.9900`) |
| **Mean Dice (tumor only)** | **`0.8591`** (`85.91%`) |
| **Mean IoU (tumor only)** | **`0.7917`** (`79.17%`) |
| **No-Tumor False Positive Rate** | **`0.71%`** (`0.0071`) |
| **Total Test Samples** | **`1,000`** |
| **Best Validation Checkpoint** | **Epoch `71`** (`val_loss = 0.7819`, `val_acc = 98.93%`) |

### Training Curves (`200` Epochs)

![Training and validation loss and accuracy curves](results/training_curves.svg)

> Validation loss reached its minimum at **epoch 71** (`0.7819`, `98.93%` val accuracy) and then gradually diverged upward as training loss approached `0.17` (`100%` train accuracy) — making `best_pipeline_model.pth` (selected strictly by val loss) the evaluated checkpoint.

### Sample Test Predictions (`Input | Ground Truth | Prediction`)

| Meningioma (class `1` → `1`) | Pituitary (class `2` → `2`) | No Tumor (class `3` → `3`) |
| :---: | :---: | :---: |
| ![Meningioma sample](results/preview_0_true_1_pred_1.png) | ![Pituitary sample](results/preview_1_true_2_pred_2.png) | ![No tumor sample](results/preview_3_true_3_pred_3.png) |

The full training archive (**[Brain_Tumor_SSLA_Results.zip — 798.6 MB](https://github.com/singamhemanthveerakumar/computervision/releases/download/v1.0.0/Brain_Tumor_SSLA_Results.zip)**, including all checkpoints and exact CSV splits) is hosted under **[Release `v1.0.0`](https://github.com/singamhemanthveerakumar/computervision/releases/tag/v1.0.0)** rather than Git history (Git enforces a 100 MB per-file limit).

---

## Repository Structure

```text
.
├── train_brain_tumor_ssla.py   # End-to-end training, resume, and evaluation script
├── results/
│   ├── final_test_summary.csv  # Test-set classification & segmentation metrics
│   ├── training_metrics.csv    # Per-epoch train/val history (200 epochs)
│   ├── training_curves.svg     # Loss & accuracy plot highlighting best epoch 71
│   └── preview_*.png           # 8 side-by-side test predictions
├── requirements.txt            # Core Python dependencies
├── .gitignore                  # Excludes checkpoints (*.pth) and large archives (*.zip)
└── README.md
```

---

## Author

**Singam Hemanth Veera Kumar** · B.Tech in Artificial Intelligence & Data Science, Amrita Vishwa Vidyapeetham  
[GitHub](https://github.com/singamhemanthveerakumar) · `singamhemanthveerakumar@gmail.com`
