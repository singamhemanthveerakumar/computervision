import os, re, math, time, shutil
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.ops as ops
from sklearn.metrics import classification_report, confusion_matrix

# =====================================================================
# 1. CONFIG
# =====================================================================
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
cv2.setNumThreads(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = device.type == 'cuda'
torch.backends.cudnn.benchmark = True
print(f"Device: {device} | AMP: {USE_AMP}")

RESULTS_DIR = "/kaggle/working/Brain_Tumor_SSLA_Results"
RESUME = True
EPOCHS = 200
BATCH_SIZE = 8           # lower to 4 if CUDA OOM
IMG = 512
MAX_HOURS = 11.0
TF_PROB = 0.5
VAL_FRAC = 0.15          # fraction of the official train split used for validation
MILESTONES = {25, 50, 75, 100, 125, 150, 175, 200}

if not RESUME and os.path.exists(RESULTS_DIR):
    shutil.rmtree(RESULTS_DIR)
os.makedirs(RESULTS_DIR, exist_ok=True)
T_START = time.time()

# =====================================================================
# 2. FOLDER-BASED DATA DISCOVERY (BRISC 2025 original layout)
# =====================================================================
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

DATASET_ROOT = None
for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
    low = {d.lower(): d for d in dirs}
    c = next((low[k] for k in low if 'classification' in k), None)
    s = next((low[k] for k in low if 'segmentation' in k), None)
    if c and s:
        DATASET_ROOT, CLS_NAME, SEG_NAME = root, c, s
        break
if DATASET_ROOT is None:
    print("Mounted contents:", os.listdir("/kaggle/input") if os.path.exists("/kaggle/input") else "no /kaggle/input")
    raise FileNotFoundError("No classification/segmentation folders under /kaggle/input. "
                            "Check the right sidebar > Input: the BRISC 2025 dataset must be attached.")
CLS_ROOT = os.path.join(DATASET_ROOT, CLS_NAME)
SEG_ROOT = os.path.join(DATASET_ROOT, SEG_NAME)
print("Dataset root:", DATASET_ROOT)

def norm_class(name):
    n = name.lower().strip().replace(' ', '_').replace('-', '_')
    return {'notumor': 'no_tumor', 'no_tumour': 'no_tumor', 'normal': 'no_tumor', 'none': 'no_tumor',
            'gl': 'glioma', 'me': 'meningioma', 'pi': 'pituitary'}.get(n, n)

class_map = {'glioma': 0, 'meningioma': 1, 'pituitary': 2, 'no_tumor': 3}
CLASS_NAMES = list(class_map.keys())

# ---- masks: any image file inside a folder whose name contains 'mask' ----
mask_mapping = {}
for r, d, f in os.walk(SEG_ROOT, followlinks=True):
    rel_parts = os.path.relpath(r, SEG_ROOT).lower().split(os.sep)
    if any('mask' in p for p in rel_parts):
        for x in f:
            if x.lower().endswith(IMG_EXT):
                stem = os.path.splitext(x)[0]
                full = os.path.join(r, x)
                mask_mapping[stem] = full
                mask_mapping[re.sub(r'[_-]?mask$', '', stem, flags=re.I)] = full
print(f"Mapped {len(mask_mapping)} mask keys.")
if len(mask_mapping) == 0:
    raise RuntimeError("No mask files found under segmentation_task (looked for folders named *mask*).")

# ---- images + labels from classification_task/<split>/<class>/ ----
records, unknown_dirs = [], set()
for r, d, f in os.walk(CLS_ROOT, followlinks=True):
    for x in f:
        if not x.lower().endswith(IMG_EXT):
            continue
        parts = os.path.relpath(os.path.join(r, x), CLS_ROOT).split(os.sep)
        split = parts[0].lower() if parts[0].lower() in ('train', 'test') else None
        label = None
        for p in reversed(parts[:-1]):
            if norm_class(p) in class_map:
                label = class_map[norm_class(p)]; break
        if label is None:
            unknown_dirs.add(os.sep.join(parts[:-1])); continue
        records.append({'image_path': os.path.join(r, x), 'stem': os.path.splitext(x)[0],
                        'split': split, 'label': label})
if unknown_dirs:
    print("[Warn] Images in folders not recognized as a class:", sorted(unknown_dirs)[:10])

df = pd.DataFrame(records).drop_duplicates(subset=['image_path']).reset_index(drop=True)
if len(df) == 0:
    raise RuntimeError("No images found under classification_task with recognizable class folders.")
df['mask_path'] = df.apply(lambda r: "" if r['label'] == 3 else mask_mapping.get(r['stem'], ""), axis=1)
df['patient_id'] = df['stem']   # BRISC has no patient IDs

print("\nImages per split/class:\n", pd.crosstab(df['split'].fillna('NONE'), df['label'].map(lambda i: CLASS_NAMES[i])))
tumor = df['label'] != 3
no_mask = tumor & (df['mask_path'] == "")
print(f"Tumor images without a matching mask: {no_mask.sum()} / {tumor.sum()}")
if no_mask.sum() > 0:
    print("  e.g. image stems:", df.loc[no_mask, 'stem'].head(3).tolist(), "| mask keys:", list(mask_mapping.keys())[:3])
if tumor.sum() > 0 and no_mask.sum() > 0.5 * tumor.sum():
    raise RuntimeError("Most tumor images have no mask: image and mask filenames don't match.")
df = df[~no_mask].reset_index(drop=True)
if df['split'].isna().any():
    raise RuntimeError("Some images are not under a 'train' or 'test' folder; cannot build the official split.")

# ---- official test split; validation carved from official train, per class ----
test_df = df[df['split'] == 'test'].copy()
pool = df[df['split'] == 'train']
rng = np.random.RandomState(SEED)
tr_parts, va_parts = [], []
for c in sorted(pool['label'].unique()):
    cdf = pool[pool['label'] == c]
    idx = rng.permutation(len(cdf))
    n_val = int(round(len(cdf) * VAL_FRAC))
    va_parts.append(cdf.iloc[idx[:n_val]]); tr_parts.append(cdf.iloc[idx[n_val:]])
train_df = pd.concat(tr_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
val_df = pd.concat(va_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
test_df = test_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
if len(train_df) == 0 or len(test_df) == 0:
    raise RuntimeError(f"Empty split: train={len(train_df)} test={len(test_df)}")
for n_, d_ in [("train", train_df), ("val", val_df), ("test", test_df)]:
    d_.to_csv(os.path.join(RESULTS_DIR, f"{n_}_split.csv"), index=False)
print(f"Splits: Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)} (test = official BRISC test set)")

# =====================================================================
# 3. DATASET
# =====================================================================
class BrainTumorDataset(Dataset):
    def __init__(self, dataframe, augment=False):
        self.imgs = dataframe['image_path'].tolist()
        self.masks = dataframe['mask_path'].tolist()
        self.labels = dataframe['label'].tolist()
        self.augment = augment

    def __len__(self): return len(self.imgs)

    def __getitem__(self, i):
        img = cv2.imread(self.imgs[i], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Cannot read image: {self.imgs[i]}")
        img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        mask = np.zeros((IMG, IMG), dtype=np.uint8)
        if self.masks[i]:
            m = cv2.imread(self.masks[i], cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise IOError(f"Cannot read mask: {self.masks[i]}")
            mask = (cv2.resize(m, (IMG, IMG), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        if self.augment and np.random.rand() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1]); mask = np.ascontiguousarray(mask[:, ::-1])
        return {'image': torch.from_numpy(img.astype(np.float32) / 255.0)[None],
                'mask': torch.from_numpy(mask.astype(np.float32))[None],
                'label': torch.tensor(self.labels[i], dtype=torch.long)}

train_loader = DataLoader(BrainTumorDataset(train_df, True), batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True, persistent_workers=True, drop_last=True)
val_loader = DataLoader(BrainTumorDataset(val_df), batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=2, pin_memory=True, persistent_workers=True)
test_loader = DataLoader(BrainTumorDataset(test_df), batch_size=1, shuffle=False, num_workers=0)

# =====================================================================
# 4. MODEL
# =====================================================================
class DoubleConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)

class UNetLocalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inc = DoubleConv(1, 32)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.up1 = nn.ConvTranspose2d(512, 256, 2, 2); self.c1 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2); self.c2 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, 2);  self.c3 = DoubleConv(128, 64)
        self.up4 = nn.ConvTranspose2d(64, 32, 2, 2);   self.c4 = DoubleConv(64, 32)
        self.mask_head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x1 = self.inc(x); x2 = self.down1(x1); x3 = self.down2(x2)
        x4 = self.down3(x3); x5 = self.down4(x4)
        d4 = self.c1(torch.cat([self.up1(x5), x4], 1))
        d3 = self.c2(torch.cat([self.up2(d4), x3], 1))
        d2 = self.c3(torch.cat([self.up3(d3), x2], 1))
        feat = self.c4(torch.cat([self.up4(d2), x1], 1))
        return self.mask_head(feat), feat

class MultiHeadLinearAttention(nn.Module):
    def __init__(self, dim=384, heads=6):
        super().__init__()
        self.h, self.hd = heads, dim // heads
        self.q = nn.Linear(dim, dim); self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim); self.out = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            q, k, v = [p(x).reshape(B, N, self.h, self.hd).permute(0, 2, 1, 3) for p in (self.q, self.k, self.v)]
            s = 1.0 / math.sqrt(self.hd)
            Q = F.elu(q * s) + 1.0
            K = F.elu(k * s) + 1.0
            KV = torch.einsum('bhnk,bhnv->bhkv', K, v)
            Z = 1.0 / (torch.einsum('bhnk,bhk->bhn', Q, K.sum(2)) + 1e-4)
            o = torch.einsum('bhnk,bhkv,bhn->bhnv', Q, KV, Z)
            return self.out(o.permute(0, 2, 1, 3).reshape(B, N, C))

class TransformerBlock(nn.Module):
    def __init__(self, dim=384, heads=6):
        super().__init__()
        self.n1 = nn.LayerNorm(dim); self.attn = MultiHeadLinearAttention(dim, heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))

@torch.no_grad()
def mask_to_boxes(binary, pad_ratio=0.15, min_pixels=20, jitter=0.0):
    """[B,H,W] bool -> [B,5] (batch_idx, x1, y1, x2, y2), integer-valued, x2/y2 exclusive."""
    B, H, W = binary.shape
    dev = binary.device
    binary = binary.bool()
    area = binary.flatten(1).sum(1)
    rows, cols = binary.any(2), binary.any(1)
    ar = torch.arange(H, device=dev).expand(B, -1)
    ac = torch.arange(W, device=dev).expand(B, -1)
    y_min = torch.where(rows, ar, H).min(1).values.float()
    y_max = (torch.where(rows, ar, -1).max(1).values + 1).float()
    x_min = torch.where(cols, ac, W).min(1).values.float()
    x_max = (torch.where(cols, ac, -1).max(1).values + 1).float()
    bw, bh = x_max - x_min, y_max - y_min
    x1, x2 = x_min - bw * pad_ratio, x_max + bw * pad_ratio
    y1, y2 = y_min - bh * pad_ratio, y_max + bh * pad_ratio
    if jitter > 0:
        r = lambda: (torch.rand(B, device=dev) * 2 - 1) * jitter
        x1, x2 = x1 + r() * bw, x2 + r() * bw
        y1, y2 = y1 + r() * bh, y2 + r() * bh
    x1, y1 = x1.floor().clamp(0, W - 1), y1.floor().clamp(0, H - 1)
    x2, y2 = x2.ceil().clamp(1, W), y2.ceil().clamp(1, H)
    valid = (area >= min_pixels) & ((x2 - x1) >= 16) & ((y2 - y1) >= 16)
    default = torch.tensor([W / 4, H / 4, 3 * W / 4, 3 * H / 4], device=dev)
    coords = torch.stack([x1, y1, x2, y2], 1)
    coords = torch.where(valid[:, None], coords, default[None].expand(B, -1))
    return torch.cat([torch.arange(B, device=dev, dtype=torch.float32)[:, None], coords], 1)

class FullPipelineModel(nn.Module):
    def __init__(self, dim=384, heads=6, depth=4, num_classes=4):
        super().__init__()
        self.stage1_unet = UNetLocalizer()
        self.patch_proj = nn.Conv2d(33, dim, 16, 16)         # 128x128 ROI -> 8x8 tokens
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 65, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.transformer = nn.Sequential(*[TransformerBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.cls_head = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, num_classes))
        self.seg_decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, 128, 2, 2), DoubleConv(128, 128),
            nn.ConvTranspose2d(128, 64, 2, 2), DoubleConv(64, 64),
            nn.ConvTranspose2d(64, 32, 2, 2), DoubleConv(32, 32),
            nn.ConvTranspose2d(32, 16, 2, 2), DoubleConv(16, 16),
            nn.Conv2d(16, 1, 1))

    def forward(self, x, gt_boxes=None, tf_prob=0.0):
        B = x.shape[0]
        coarse_logits, dense = self.stage1_unet(x)
        boxes = mask_to_boxes(torch.sigmoid(coarse_logits.detach().float())[:, 0] > 0.5)
        if gt_boxes is not None and tf_prob > 0:
            use_gt = (torch.rand(B, device=x.device) < tf_prob)[:, None]
            boxes = torch.where(use_gt, gt_boxes, boxes)

        feat = torch.cat([x, dense], 1).float()
        roi = ops.roi_align(feat, boxes.float(), output_size=(128, 128), spatial_scale=1.0, aligned=True)
        patches = self.patch_proj(roi).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls_token.expand(B, -1, -1), patches], 1) + self.pos_embed
        tokens = self.norm(self.transformer(tokens))
        cls_out = self.cls_head(tokens[:, 0])
        sp = tokens[:, 1:].transpose(1, 2).reshape(B, -1, 8, 8)
        roi_logits = self.seg_decoder(sp)
        return coarse_logits, roi_logits, cls_out, boxes

# =====================================================================
# 5. LOSS / OPTIMIZER / RESUME
# =====================================================================
class DiceBCELoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__(); self.smooth = smooth; self.bce = nn.BCEWithLogitsLoss()
    def forward(self, logits, targets):
        logits = logits.float()
        bce = self.bce(logits, targets)
        p = torch.sigmoid(logits).flatten(1); t = targets.flatten(1)
        inter = (p * t).sum(1)
        dice = (2 * inter + self.smooth) / (p.sum(1) + t.sum(1) + self.smooth)
        return bce + (1 - dice.mean())

model = FullPipelineModel().to(device)
crit_cls, crit_seg = nn.CrossEntropyLoss(), DiceBCELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

def compute_loss(images, masks, labels, tf_prob):
    gt_boxes = mask_to_boxes(masks[:, 0] > 0.5, jitter=0.1) if tf_prob > 0 else None
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP):
        coarse, roi_logits, cls_out, boxes = model(images, gt_boxes, tf_prob)
    gt_roi = ops.roi_align(masks, boxes, output_size=(128, 128), spatial_scale=1.0, aligned=True)
    l = crit_seg(coarse, masks) + 2.0 * crit_seg(roi_logits, gt_roi) + crit_cls(cls_out.float(), labels)
    return l, cls_out

LAST = os.path.join(RESULTS_DIR, "last.pth")
BEST = os.path.join(RESULTS_DIR, "best_pipeline_model.pth")
start_epoch, best_val_loss, history = 0, float('inf'), []
if RESUME and os.path.exists(LAST):
    ck = torch.load(LAST, map_location=device, weights_only=False)
    model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
    scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
    start_epoch, best_val_loss, history = ck['epoch'], ck['best_val_loss'], ck['history']
    print(f"Resumed from epoch {start_epoch}")

# =====================================================================
# 6. TRAINING
# =====================================================================
for epoch in range(start_epoch, EPOCHS):
    if (time.time() - T_START) / 3600 > MAX_HOURS:
        print(f"[Time guard] Stopping before epoch {epoch+1}; rerun the notebook to resume."); break
    t0 = time.time()
    model.train()
    run_loss, correct, total = 0.0, 0, 0
    for step, b in enumerate(train_loader):
        images = b['image'].to(device, non_blocking=True)
        masks = b['mask'].to(device, non_blocking=True)
        labels = b['label'].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss, cls_out = compute_loss(images, masks, labels, TF_PROB)
        if not torch.isfinite(loss):
            print(f"[Warn] non-finite loss at step {step+1}, skipping"); continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        run_loss += loss.item() * images.size(0)
        correct += (cls_out.argmax(1) == labels).sum().item(); total += images.size(0)
        if (step + 1) % 150 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] Step [{step+1}/{len(train_loader)}] Loss: {loss.item():.4f}", flush=True)
    scheduler.step()
    tr_loss, tr_acc = run_loss / max(total, 1), correct / max(total, 1)

    model.eval()
    v_loss, v_correct, v_total = 0.0, 0, 0
    with torch.no_grad():
        for b in val_loader:
            images, masks, labels = b['image'].to(device), b['mask'].to(device), b['label'].to(device)
            loss, cls_out = compute_loss(images, masks, labels, 0.0)
            if torch.isfinite(loss): v_loss += loss.item() * images.size(0)
            v_correct += (cls_out.argmax(1) == labels).sum().item(); v_total += images.size(0)
    v_loss, v_acc = v_loss / max(v_total, 1), v_correct / max(v_total, 1)

    print(f"--> Epoch [{epoch+1}/{EPOCHS}] ({time.time()-t0:.0f}s) | Train {tr_loss:.4f}/{tr_acc:.4f} | "
          f"Val {v_loss:.4f}/{v_acc:.4f} | LR {scheduler.get_last_lr()[0]:.6f}", flush=True)
    history.append({'epoch': epoch + 1, 'train_loss': tr_loss, 'train_acc': tr_acc,
                    'val_loss': v_loss, 'val_acc': v_acc, 'sec': time.time() - t0})
    pd.DataFrame(history).to_csv(os.path.join(RESULTS_DIR, "training_metrics.csv"), index=False)

    if v_loss > 0 and v_loss < best_val_loss:
        best_val_loss = v_loss
        torch.save(model.state_dict(), BEST)
        print(f"--> [Best] val loss {best_val_loss:.4f}", flush=True)

    torch.save({'epoch': epoch + 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                'best_val_loss': best_val_loss, 'history': history}, LAST)
    if (epoch + 1) in MILESTONES:
        torch.save(model.state_dict(), os.path.join(RESULTS_DIR, f"milestone_epoch_{epoch+1}.pth"))

# =====================================================================
# 7. TEST EVALUATION
# =====================================================================
print("\nFinal evaluation on test set...")
if os.path.exists(BEST):
    model.load_state_dict(torch.load(BEST, map_location=device, weights_only=True))
model.eval()

def seg_metrics(pred, gt):
    inter = np.logical_and(pred, gt).sum(); union = np.logical_or(pred, gt).sum()
    return (2 * inter + 1e-6) / (pred.sum() + gt.sum() + 1e-6), (inter + 1e-6) / (union + 1e-6)

dice_l, iou_l, y_true, y_pred, fp_notumor, n_notumor, previews = [], [], [], [], 0, 0, 0
with torch.no_grad():
    for b in tqdm(test_loader, desc="Evaluating"):
        images = b['image'].to(device)
        gt = (b['mask'].numpy()[0, 0] > 0.5).astype(np.uint8)
        label = b['label'].item()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP):
            _, roi_logits, cls_out, boxes = model(images)
        pred_cls = cls_out.argmax(1).item()
        y_true.append(label); y_pred.append(pred_cls)

        x1, y1, x2, y2 = [int(v) for v in boxes[0, 1:].cpu().tolist()]
        roi = torch.sigmoid(roi_logits[0, 0].float()).cpu().numpy()
        canvas = np.zeros((IMG, IMG), dtype=np.float32)
        if x2 > x1 and y2 > y1:
            canvas[y1:y2, x1:x2] = cv2.resize(roi, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        pred_bin = (canvas > 0.5).astype(np.uint8)

        if label != 3:
            d, j = seg_metrics(pred_bin, gt); dice_l.append(d); iou_l.append(j)
        else:
            n_notumor += 1; fp_notumor += int(pred_bin.sum() > 0)

        if previews < 8:
            vis = (images[0, 0].cpu().numpy() * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(RESULTS_DIR, f"preview_{previews}_true_{label}_pred_{pred_cls}.png"),
                        np.hstack([vis, gt * 255, pred_bin * 255]))
            previews += 1

acc = float((np.array(y_true) == np.array(y_pred)).mean())
summary = pd.DataFrame([{
    'Test_Classification_Accuracy': acc,
    'Mean_Dice_tumor_only': float(np.mean(dice_l)) if dice_l else float('nan'),
    'Mean_IoU_tumor_only': float(np.mean(iou_l)) if iou_l else float('nan'),
    'NoTumor_FalsePositive_Rate': fp_notumor / max(n_notumor, 1),
    'Total_Test_Samples': len(y_true)}])
summary.to_csv(os.path.join(RESULTS_DIR, "final_test_summary.csv"), index=False)
print(summary.to_string(index=False))
print(classification_report(y_true, y_pred, labels=[0, 1, 2, 3], target_names=CLASS_NAMES, zero_division=0))
print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]))

shutil.make_archive("/kaggle/working/Brain_Tumor_SSLA_Results", 'zip', RESULTS_DIR)
print("Packaged: /kaggle/working/Brain_Tumor_SSLA_Results.zip")
