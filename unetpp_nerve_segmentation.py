"""
UNet++ for the Kaggle Ultrasound Nerve Segmentation competition
================================================================

Run cell by cell in Spyder (click in a "# %%" cell, press Shift+Enter),
or the whole file with F5. Restart the kernel first (Consoles > Restart kernel)
so the MPS setting in cell 1 takes effect.

Expected folder layout (from the Kaggle download):
    ~/Desktop/CINF625/ultrasound-nerve-segmentation/
        train/   1_1.tif, 1_1_mask.tif, 1_2.tif, 1_2_mask.tif, ...  (5635 pairs)
        test/    1.tif, 2.tif, ... 5508.tif
        train_masks.csv          (optional, used only for a sanity check)
        sample_submission.csv    (optional, used only for a sanity check)

What it does:
    1. Loads and resizes all images (cached to .npy after the first run)
    2. Splits train/validation BY PATIENT so validation scores are honest
    3. Trains a UNet++ (ResNet34 encoder) with BCE + Dice loss on Apple MPS
    4. Tunes the probability threshold and a "minimum nerve size" filter
    5. Predicts the test set and writes outputs/submission.csv in Kaggle's RLE format

Extra package needed beyond your earlier setup: none
(segmentation-models-pytorch, opencv-python, scikit-learn, pandas, tqdm).
"""

# %% 1. Settings  -- edit these
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must be set before importing torch

from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "CINF625" / "ultrasound-nerve-segmentation"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
OUT_DIR = DATA_DIR / "outputs"          # cache, model weights, plots, submission
OUT_DIR.mkdir(exist_ok=True)

ORIG_H, ORIG_W = 420, 580               # original image size
IMG_H, IMG_W = 224, 320                 # training size (UNet++ needs multiples of 32)

ENCODER = "resnet34"                    # try "efficientnet-b0" or "resnet18" too
ENCODER_WEIGHTS = "imagenet"            # set to None to train from scratch (no download)
BATCH_SIZE = 16                         # lower to 8 if you run out of memory
EPOCHS = 25
LR = 3e-4
N_VAL_PATIENTS = 7                      # 7 of 47 patients (~15%) held out for validation
SEED = 42

QUICK_TEST = False                      # True = tiny subset + 1 epoch, just to check it runs


# %% 2. Imports and device
import time
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    import segmentation_models_pytorch as smp
except ImportError as e:
    raise ImportError("Run:  pip install segmentation-models-pytorch") from e

np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"PyTorch {torch.__version__} | smp {smp.__version__} | device: {device}")
assert TRAIN_DIR.is_dir(), f"Can't find {TRAIN_DIR}"
assert TEST_DIR.is_dir(), f"Can't find {TEST_DIR}"


# %% 3. Helper functions (loading, RLE encoding, Dice)
def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Could not read {path}")
    return img


def load_train(train_dir):
    """Returns resized images (uint8), masks (bool), subject ids, image ids."""
    files = [p for p in train_dir.glob("*.tif") if not p.stem.endswith("_mask")]
    # "12_34.tif" -> subject 12, image 34; sort numerically
    files.sort(key=lambda p: tuple(int(x) for x in p.stem.split("_")))
    n = len(files)
    images = np.empty((n, IMG_H, IMG_W), np.uint8)
    masks = np.empty((n, IMG_H, IMG_W), bool)
    subjects = np.empty(n, int)
    img_ids = np.empty(n, int)
    for i, p in enumerate(tqdm(files, desc="train images")):
        s, k = (int(x) for x in p.stem.split("_"))
        subjects[i], img_ids[i] = s, k
        img = read_gray(p)
        msk = read_gray(p.with_name(p.stem + "_mask.tif"))
        images[i] = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        masks[i] = cv2.resize(msk, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST) > 0
    return images, masks, subjects, img_ids


def load_test(test_dir):
    files = sorted(test_dir.glob("*.tif"), key=lambda p: int(p.stem))
    images = np.empty((len(files), IMG_H, IMG_W), np.uint8)
    ids = np.empty(len(files), int)
    for i, p in enumerate(tqdm(files, desc="test images")):
        ids[i] = int(p.stem)
        images[i] = cv2.resize(read_gray(p), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return images, ids


def rle_encode(mask):
    """Kaggle format: 1-indexed pixels numbered top-to-bottom, then left-to-right."""
    pixels = np.concatenate([[0], mask.T.flatten().astype(np.uint8), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def rle_decode(rle, shape=(ORIG_H, ORIG_W)):
    flat = np.zeros(shape[0] * shape[1], bool)
    if isinstance(rle, str) and rle.strip():
        nums = list(map(int, rle.split()))
        for start, length in zip(nums[0::2], nums[1::2]):
            flat[start - 1:start - 1 + length] = True
    return flat.reshape(shape[1], shape[0]).T


def dice_per_image(pred, true):
    """Competition metric: per-image Dice, with empty-vs-empty scoring 1."""
    pred, true = pred.astype(bool), true.astype(bool)
    inter = (pred & true).sum(axis=(1, 2))
    total = pred.sum(axis=(1, 2)) + true.sum(axis=(1, 2))
    return np.where(total == 0, 1.0, 2.0 * inter / np.maximum(total, 1))


def postprocess(probs, threshold, min_area):
    """Threshold, then wipe out predictions smaller than min_area pixels."""
    pred = probs > threshold
    area = pred.sum(axis=(1, 2))
    pred[area < min_area] = False
    return pred


# %% 4. Load data (cached after first run)
cache = OUT_DIR / f"cache_{IMG_H}x{IMG_W}.npz"
if cache.exists():
    d = np.load(cache)
    X, Y, subjects, img_ids, X_test, test_ids = (d[k] for k in
        ["X", "Y", "subjects", "img_ids", "X_test", "test_ids"])
    print("Loaded cached arrays from", cache)
else:
    X, Y, subjects, img_ids = load_train(TRAIN_DIR)
    X_test, test_ids = load_test(TEST_DIR)
    np.savez(cache, X=X, Y=Y, subjects=subjects, img_ids=img_ids,
             X_test=X_test, test_ids=test_ids)
    print("Saved cache to", cache)

print(f"train: {X.shape}, test: {X_test.shape}, patients: {len(np.unique(subjects))}")
print(f"images with a nerve: {Y.any(axis=(1, 2)).mean():.1%}")


# %% 5. Sanity checks: RLE format and a look at the data
masks_csv = DATA_DIR / "train_masks.csv"
if masks_csv.exists():
    # Decode a few masks from the CSV, re-encode them, and compare against the .tif masks
    df = pd.read_csv(masks_csv)
    sample = df[df.pixels.notna()].head(5)
    for _, r in sample.iterrows():
        tif = read_gray(TRAIN_DIR / f"{r.subject}_{r.img}_mask.tif") > 0
        assert (rle_decode(r.pixels) == tif).all(), "RLE decode mismatch"
        assert rle_encode(tif) == r.pixels, "RLE encode mismatch"
    print("RLE encode/decode matches train_masks.csv")
else:
    print("train_masks.csv not found in DATA_DIR; skipping RLE check")

fig, axes = plt.subplots(2, 5, figsize=(15, 5))
show = np.where(Y.any(axis=(1, 2)))[0][:5]
for j, i in enumerate(show):
    axes[0, j].imshow(X[i], cmap="gray")
    axes[0, j].set_title(f"subject {subjects[i]}, img {img_ids[i]}")
    axes[1, j].imshow(X[i], cmap="gray")
    axes[1, j].contour(Y[i], colors="r", linewidths=1)
for ax in axes.ravel():
    ax.axis("off")
plt.suptitle("Training images (bottom: nerve outline in red)")
plt.tight_layout(); plt.show()


# %% 6. Train/validation split by patient
rng = np.random.default_rng(SEED)
patients = np.unique(subjects)
val_patients = rng.choice(patients, size=N_VAL_PATIENTS, replace=False)
val_mask = np.isin(subjects, val_patients)
tr_idx, va_idx = np.where(~val_mask)[0], np.where(val_mask)[0]

if QUICK_TEST:
    tr_idx, va_idx = tr_idx[:300], va_idx[:100]
    EPOCHS = 1

MEAN = X[tr_idx].mean() / 255.0
STD = X[tr_idx].std() / 255.0
print(f"validation patients: {sorted(val_patients.tolist())}")
print(f"train images: {len(tr_idx)} | val images: {len(va_idx)} | mean {MEAN:.3f} std {STD:.3f}")


# %% 7. Dataset and DataLoaders
class NerveDataset(Dataset):
    def __init__(self, images, masks=None, augment=False):
        self.images, self.masks, self.augment = images, masks, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = self.images[i].astype(np.float32) / 255.0
        msk = self.masks[i].astype(np.float32) if self.masks is not None else None
        if self.augment:
            if np.random.rand() < 0.5:                       # horizontal flip
                img = img[:, ::-1]
                msk = msk[:, ::-1]
            img = img * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05)
            img = np.clip(img, 0, 1)
        img = (img - MEAN) / STD
        img_t = torch.from_numpy(np.ascontiguousarray(img)[None]).float()
        if msk is None:
            return img_t
        return img_t, torch.from_numpy(np.ascontiguousarray(msk)[None]).float()


# num_workers=0: multiprocessing workers misbehave inside Spyder on macOS
train_loader = DataLoader(NerveDataset(X[tr_idx], Y[tr_idx], augment=True),
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
val_loader = DataLoader(NerveDataset(X[va_idx], Y[va_idx]),
                        batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=0)


# %% 8. Model: UNet++
model = smp.UnetPlusPlus(
    encoder_name=ENCODER,
    encoder_weights=ENCODER_WEIGHTS,   # downloads ImageNet weights on first run
    in_channels=1,                     # grayscale
    classes=1,                         # nerve vs background
).to(device)
print(f"UNet++ ({ENCODER}) parameters: {sum(p.numel() for p in model.parameters()):,}")

bce = nn.BCEWithLogitsLoss()
dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)


def loss_fn(logits, target):
    return bce(logits, target) + dice_loss(logits, target)


@torch.no_grad()
def predict_probs(model, loader, tta=False):
    """Returns sigmoid probabilities as a (N, H, W) float32 numpy array."""
    model.eval()
    out = []
    for batch in loader:
        imgs = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device)
        p = torch.sigmoid(model(imgs))
        if tta:  # average with the prediction on the flipped image
            p = (p + torch.sigmoid(model(imgs.flip(-1))).flip(-1)) / 2
        out.append(p[:, 0].cpu().numpy())
    return np.concatenate(out)


# %% 9. Train
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
best_path = OUT_DIR / f"unetpp_{ENCODER}_best.pt"
history = {"train_loss": [], "val_dice": []}
best_dice = -1.0
Y_val = Y[va_idx]

for epoch in range(1, EPOCHS + 1):
    model.train()
    t0, running = time.time(), 0.0
    for imgs, msks in tqdm(train_loader, desc=f"epoch {epoch}/{EPOCHS}", leave=False):
        imgs, msks = imgs.to(device), msks.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(imgs), msks)
        loss.backward()
        optimizer.step()
        running += loss.item()
    scheduler.step()

    val_probs = predict_probs(model, val_loader)
    val_dice = dice_per_image(val_probs > 0.5, Y_val).mean()
    history["train_loss"].append(running / len(train_loader))
    history["val_dice"].append(val_dice)

    flag = ""
    if val_dice > best_dice:
        best_dice = val_dice
        torch.save(model.state_dict(), best_path)
        flag = "  <- best, saved"
    print(f"epoch {epoch:2d} | loss {history['train_loss'][-1]:.4f} | "
          f"val Dice {val_dice:.4f} | {time.time() - t0:.0f}s{flag}")

print(f"Best validation Dice: {best_dice:.4f}  (weights in {best_path})")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.plot(history["train_loss"], marker="o"); a1.set_title("Train loss (BCE + Dice)"); a1.set_xlabel("epoch")
a2.plot(history["val_dice"], marker="o", color="tab:green"); a2.set_title("Validation Dice"); a2.set_xlabel("epoch")
plt.tight_layout(); plt.savefig(OUT_DIR / "training_curves.png", dpi=120); plt.show()


# %% 10. Tune threshold and minimum-area filter on validation
# Many images have no nerve; deleting tiny predicted blobs is a big win on this metric.
model.load_state_dict(torch.load(best_path, map_location=device))
val_probs = predict_probs(model, val_loader, tta=True)

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
min_areas = [0, 250, 500, 750, 1000, 1250, 1500, 2000]   # in resized (224x320) pixels
scores = np.array([[dice_per_image(postprocess(val_probs, t, a), Y_val).mean()
                    for a in min_areas] for t in thresholds])
bi, bj = np.unravel_index(scores.argmax(), scores.shape)
BEST_T, BEST_AREA = thresholds[bi], min_areas[bj]
print(f"No post-processing (t=0.5, area=0): {scores[thresholds.index(0.5), 0]:.4f}")
print(f"Best: threshold={BEST_T}, min_area={BEST_AREA} -> val Dice {scores[bi, bj]:.4f}")

plt.figure(figsize=(8, 4))
plt.imshow(scores, cmap="viridis", aspect="auto")
plt.xticks(range(len(min_areas)), min_areas); plt.yticks(range(len(thresholds)), thresholds)
plt.xlabel("min area (pixels)"); plt.ylabel("threshold"); plt.colorbar(label="val Dice")
plt.title("Post-processing search"); plt.tight_layout(); plt.show()


# %% 11. Look at validation predictions
val_pred = postprocess(val_probs, BEST_T, BEST_AREA)
per_img = dice_per_image(val_pred, Y_val)
has_nerve = Y_val.any(axis=(1, 2))
print(f"Dice on images WITH a nerve: {per_img[has_nerve].mean():.4f} | "
      f"WITHOUT: {per_img[~has_nerve].mean():.4f}")

pick = np.concatenate([np.where(has_nerve)[0][:4], np.where(~has_nerve)[0][:2]])
fig, axes = plt.subplots(1, len(pick), figsize=(3 * len(pick), 3.5))
for ax, i in zip(axes, pick):
    ax.imshow(X[va_idx][i], cmap="gray")
    if Y_val[i].any():
        ax.contour(Y_val[i], colors="lime", linewidths=1)
    if val_pred[i].any():
        ax.contour(val_pred[i], colors="red", linewidths=1)
    ax.set_title(f"Dice {per_img[i]:.2f}"); ax.axis("off")
plt.suptitle("green = truth, red = prediction"); plt.tight_layout(); plt.show()


# %% 12. Predict the test set and write the submission
test_loader = DataLoader(NerveDataset(X_test), batch_size=BATCH_SIZE * 2,
                         shuffle=False, num_workers=0)
test_probs = predict_probs(model, test_loader, tta=True)

scale = (ORIG_H * ORIG_W) / (IMG_H * IMG_W)       # area filter in original-size pixels
rows = []
for img_id, p in zip(tqdm(test_ids, desc="encoding"), test_probs):
    full = cv2.resize(p, (ORIG_W, ORIG_H), interpolation=cv2.INTER_LINEAR) > BEST_T
    if full.sum() < BEST_AREA * scale:
        full[:] = False
    rows.append((int(img_id), rle_encode(full) if full.any() else ""))

sub = pd.DataFrame(rows, columns=["img", "pixels"]).sort_values("img")
sub_path = OUT_DIR / "submission.csv"
sub.to_csv(sub_path, index=False)
print(f"Wrote {sub_path}: {len(sub)} rows, {(sub.pixels != '').mean():.1%} with a predicted nerve")

sample_csv = DATA_DIR / "sample_submission.csv"
if sample_csv.exists():
    assert set(pd.read_csv(sample_csv).img) == set(sub.img), "image ids differ from sample_submission"
    print("Image ids match sample_submission.csv")

# Submit from the terminal (late submissions are still scored):
#   kaggle competitions submit -c ultrasound-nerve-segmentation \
#       -f ~/Desktop/CINF625/ultrasound-nerve-segmentation/outputs/submission.csv -m "UNet++ resnet34"
