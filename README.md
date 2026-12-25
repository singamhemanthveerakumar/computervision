# Brain Tumor SSLA (U-Net + Linear-Attention Transformer)

Two-stage PyTorch pipeline for joint **brain tumor localization, segmentation, and 4-class classification** (`glioma`, `meningioma`, `pituitary`, `no_tumor`) on the **BRISC 2025** MRI dataset.

## Architecture

1. **Stage 1 — `UNetLocalizer`**: Processes the full `512×512` grayscale MRI slice to predict a coarse tumor mask and a `32`-channel dense feature map.
2. **ROI Extraction — `mask_to_boxes` + `roi_align`**: Derives padded bounding boxes (`pad_ratio=0.15`, fallback center crop for empty/`no_tumor` masks) and aligns the concatenated `[image, dense_features]` (`33` channels) to a `128×128` ROI. During training, teacher forcing (`TF_PROB=0.5`) mixes jittered ground-truth boxes with Stage 1 proposals.
3. **Stage 2 — Linear-Attention Transformer**: Projects the ROI into `8×8` patch tokens (`dim=384`, `16×16` conv), prepends a `CLS` token, and runs `4` blocks of `MultiHeadLinearAttention` (`6` heads, `ELU+1` kernel feature map in fp32 for AMP stability):
   - **Classification head** (`CLS` token) → 4 tumor classes
   - **Segmentation decoder** (`8×8` → `128×128` transposed-conv U-Net-style blocks) → refined tumor mask

## Loss & Training Setup

- **Multi-task loss**: `DiceBCE(coarse) + 2.0 * DiceBCE(roi) + CrossEntropy(cls)`
- **Optimizer & schedule**: `AdamW` (`lr=1e-4`, `weight_decay=1e-4`) with `CosineAnnealingLR` (`eta_min=1e-6`) over `200` epochs, mixed precision (`AMP`), and gradient clipping (`max_norm=1.0`)
- **Dataset splits**: Keeps the official BRISC 2025 `test` split untouched and carves a stratified `15%` validation split (`VAL_FRAC=0.15`, `SEED=42`) from `train`; random horizontal flip augmentation on train
- **Resume & Kaggle safety**: Auto-resumes from `last.pth`, saves `best_pipeline_model.pth` by validation loss, checkpoints milestones every `25` epochs, and exits gracefully before `MAX_HOURS=11.0`

## Repository Files

- `train_brain_tumor_ssla.py` — End-to-end Kaggle training & evaluation script
- `requirements.txt` — Python dependencies

## Running on Kaggle

1. Attach the **BRISC 2025** dataset under `/kaggle/input` (expects `classification_task/<split>/<class>/` and `segmentation_task/*mask*`).
2. Run `python train_brain_tumor_ssla.py` (GPU recommended; lower `BATCH_SIZE` from `8` to `4` if CUDA OOM).
3. Outputs are written to `/kaggle/working/Brain_Tumor_SSLA_Results` and archived to `Brain_Tumor_SSLA_Results.zip`:
   - `train_split.csv`, `val_split.csv`, `test_split.csv`
   - `training_metrics.csv`, `final_test_summary.csv`
   - `best_pipeline_model.pth`, `last.pth`, `milestone_epoch_*.pth`
   - `preview_*.png` (side-by-side input | ground truth | prediction)

## Results

_Results zip pending — test accuracy, tumor-only Dice/IoU, no-tumor false-positive rate, and sample previews will be added here._
