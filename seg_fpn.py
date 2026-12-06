"""
FPN (Feature Pyramid Network) for the Kaggle Ultrasound Nerve Segmentation data
===============================================================================

FPN builds a 'pyramid' of feature maps at several resolutions, passes
information from the coarse levels down to the fine ones, predicts at each level and
merges the results. It is lighter than UNet++ and often about as accurate.

Pipeline (same as the UNet++ script, plus the CNN script's metrics):
    1. Load and resize images to 224x320 (shares the UNet++ cache in outputs/ if it exists)
    2. Split BY PATIENT into train / validation / test using the SAME split as
       cnn_nerve_classification.py (test patients 6, 26, 28, 32, 33, 44, 47),
       so scores are directly comparable across your models
    3. Train FPN (Feature Pyramid Network) (ResNet34 encoder, ImageNet weights) with BCE + Dice loss
    4. Tune the probability threshold and minimum-nerve-size filter on validation
    5. Report for train, validation and test:
         - Dice (the Kaggle segmentation metric)
         - Accuracy, F1, AUC, Kappa for "is a nerve present?"
           (predicted = the cleaned-up mask is non-empty; AUC uses the image's
            highest pixel probability as its score)
         - Confusion matrices and ROC curves
    6. Optionally write a Kaggle submission for the unlabeled test folder

Run cell by cell in Spyder (Shift+Enter on each "# %%") or the whole file with F5.
Restart the kernel first so the settings in cell 1 take effect.
"""

# %% 1. Settings  -- edit these
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must be set before importing torch

from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "CINF625" / "ultrasound-nerve-segmentation"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
CACHE_DIR = DATA_DIR / "outputs"                  # image cache, shared with the UNet++ script
OUT_DIR = DATA_DIR / "outputs_fpn"             # this model's weights, plots, metrics
CACHE_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

ARCH = "FPN"                                   # segmentation_models_pytorch class name
ORIG_H, ORIG_W = 420, 580
IMG_H, IMG_W = 224, 320                           # must be divisible by 32
ENCODER = "resnet34"
ENCODER_WEIGHTS = "imagenet"                      # None = train from scratch (no download)
BATCH_SIZE = 16                                   # lower to 8 if you run out of memory
EPOCHS = 25
LR = 3e-4
N_VAL_PATIENTS = 7
N_TEST_PATIENTS = 7
SEED = 42                                         # keep 42 to match the CNN's split
QUICK_TEST = False                                # True = small subset + 1 epoch, to check it runs
DEVICE = "auto"                                   # "auto", "mps" or "cpu"
MAKE_SUBMISSION = True                            # also predict the Kaggle test folder


# %% 2. Imports and device
import faulthandler
_crash_log = open(OUT_DIR / "crash_log.txt", "w")
faulthandler.enable(file=_crash_log, all_threads=True)   # records the line if Python crashes

import time
import numpy as np

# Import torch BEFORE OpenCV (on macOS the reverse order can cause segmentation faults)
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import cv2
cv2.setNumThreads(0)
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, cohen_kappa_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve)

try:
    import segmentation_models_pytorch as smp
except ImportError as e:
    raise ImportError("Run:  pip install segmentation-models-pytorch") from e

np.random.seed(SEED)
torch.manual_seed(SEED)

if DEVICE == "auto":
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
else:
    device = torch.device(DEVICE)
print(f"PyTorch {torch.__version__} | smp {smp.__version__} | device: {device} | model: {ARCH}")
assert TRAIN_DIR.is_dir(), f"Can't find {TRAIN_DIR}"


# %% 3. Helper functions
def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Could not read {path}")
    return img


def load_train(train_dir):
    files = [p for p in train_dir.glob("*.tif") if not p.stem.endswith("_mask")]
    files.sort(key=lambda p: tuple(int(x) for x in p.stem.split("_")))
    n = len(files)
    images = np.empty((n, IMG_H, IMG_W), np.uint8)
    masks = np.empty((n, IMG_H, IMG_W), bool)
    subjects = np.empty(n, int)
    img_ids = np.empty(n, int)
    for i, p in enumerate(tqdm(files, desc="train images")):
        subjects[i], img_ids[i] = (int(x) for x in p.stem.split("_"))
        images[i] = cv2.resize(read_gray(p), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        msk = read_gray(p.with_name(p.stem + "_mask.tif"))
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


def dice_per_image(pred, true):
    """Per-image Dice; an empty prediction on an empty mask scores 1 (Kaggle rule)."""
    pred, true = pred.astype(bool), true.astype(bool)
    inter = (pred & true).sum(axis=(1, 2))
    total = pred.sum(axis=(1, 2)) + true.sum(axis=(1, 2))
    return np.where(total == 0, 1.0, 2.0 * inter / np.maximum(total, 1))


def postprocess(probs, threshold, min_area):
    pred = probs > threshold
    pred[pred.sum(axis=(1, 2)) < min_area] = False
    return pred


def classification_metrics(y_true, y_pred, y_score):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else np.nan,
        "Kappa": cohen_kappa_score(y_true, y_pred),
    }


def plot_confusion_matrices(results, title, save_path=None):
    """results: split name -> dict with y_true, y_pred."""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.5))
    axes = np.atleast_1d(axes)
    for ax, (name, r) in zip(axes, results.items()):
        cm = confusion_matrix(r["y_true"], r["y_pred"], labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        disp = ConfusionMatrixDisplay(cm, display_labels=["No nerve", "Nerve"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        for i in range(2):
            for j in range(2):
                disp.text_[i, j].set_text(f"{cm[i, j]}\n({pct[i, j]:.0%})")
        acc = (r["y_true"] == r["y_pred"]).mean()
        ax.set_title(f"{name}  (n={len(r['y_true'])}, acc={acc:.3f})")
    fig.suptitle(title + "\n(percentages are of each true class / row)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=130)
    plt.show()


def plot_roc_curves(results, title, save_path=None):
    plt.figure(figsize=(5.5, 5))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_score"])
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(r['y_true'], r['y_score']):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title(title); plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=130)
    plt.show()


# %% 4. Load data (cached after the first run, shared with the UNet++ script)
cache = CACHE_DIR / f"cache_{IMG_H}x{IMG_W}.npz"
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
print(f"train: {X.shape} | Kaggle test: {X_test.shape} | nerve present: {Y.any(axis=(1, 2)).mean():.1%}")


# %% 5. Train / validation / test split by patient (identical to the CNN script)
rng = np.random.default_rng(SEED)
patients = rng.permutation(np.unique(subjects))
test_pat = patients[:N_TEST_PATIENTS]
val_pat = patients[N_TEST_PATIENTS:N_TEST_PATIENTS + N_VAL_PATIENTS]
split = np.where(np.isin(subjects, test_pat), "test",
                 np.where(np.isin(subjects, val_pat), "val", "train"))
tr_idx, va_idx, te_idx = (np.where(split == s)[0] for s in ["train", "val", "test"])

if QUICK_TEST:
    tr_idx, va_idx, te_idx = tr_idx[:300], va_idx[:100], te_idx[:100]
    EPOCHS = 1

MEAN = X[tr_idx].mean() / 255.0
STD = X[tr_idx].std() / 255.0
for name, idx in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]:
    print(f"{name:5s}: {len(idx):5d} images | nerve present {Y[idx].any(axis=(1, 2)).mean():.1%} | "
          f"patients {sorted(np.unique(subjects[idx]).tolist())}")


# %% 6. Dataset and DataLoaders
class NerveDataset(Dataset):
    def __init__(self, images, masks=None, augment=False):
        self.images, self.masks, self.augment = images, masks, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = self.images[i].astype(np.float32) / 255.0
        msk = self.masks[i].astype(np.float32) if self.masks is not None else None
        if self.augment:
            if np.random.rand() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
            img = np.clip(img * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05), 0, 1)
        img = (img - MEAN) / STD
        img_t = torch.from_numpy(np.ascontiguousarray(img)[None]).float()
        if msk is None:
            return img_t
        return img_t, torch.from_numpy(np.ascontiguousarray(msk)[None]).float()


def make_loader(idx, augment=False, shuffle=False):
    # num_workers=0: multiprocessing workers misbehave inside Spyder on macOS
    return DataLoader(NerveDataset(X[idx], Y[idx], augment), batch_size=BATCH_SIZE,
                      shuffle=shuffle, num_workers=0, drop_last=augment)


train_loader = make_loader(tr_idx, augment=True, shuffle=True)   # drop_last avoids batch-size-1 BatchNorm errors
train_eval_loader = make_loader(tr_idx)
val_loader = make_loader(va_idx)
test_loader = make_loader(te_idx)


# %% 7. Model
model = getattr(smp, ARCH)(
    encoder_name=ENCODER,
    encoder_weights=ENCODER_WEIGHTS,   # downloads ImageNet weights on first run
    in_channels=1,
    classes=1,
).to(device)
print(f"{ARCH} ({ENCODER}) parameters: {sum(p.numel() for p in model.parameters()):,}")

bce = nn.BCEWithLogitsLoss()
dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)


def loss_fn(logits, target):
    return bce(logits, target) + dice_loss(logits, target)


@torch.no_grad()
def iter_probs(loader, tta=False):
    """Yields sigmoid probabilities per batch as (B, H, W) numpy arrays."""
    model.eval()
    for batch in loader:
        imgs = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device)
        p = torch.sigmoid(model(imgs))
        if tta:  # average with the prediction on the horizontally flipped image
            p = (p + torch.sigmoid(model(imgs.flip(-1))).flip(-1)) / 2
        yield p[:, 0].float().cpu().numpy()


def summarize(loader, Y_split, threshold, min_area, tta=True):
    """Per-image Dice, nerve present yes/no (true and predicted), and max probability."""
    dice, y_pred, y_score, start = [], [], [], 0
    for p in iter_probs(loader, tta):
        true = Y_split[start:start + len(p)]
        start += len(p)
        pred = postprocess(p, threshold, min_area)
        dice.append(dice_per_image(pred, true))
        y_pred.append(pred.any(axis=(1, 2)).astype(int))
        y_score.append(p.max(axis=(1, 2)))
    return {"dice": np.concatenate(dice), "y_true": Y_split.any(axis=(1, 2)).astype(int),
            "y_pred": np.concatenate(y_pred), "y_score": np.concatenate(y_score)}


# Smoke test: one batch through every step. If the kernel dies here,
# the last line printed shows which step failed (details in crash_log.txt).
print("smoke test: loading one batch ...", flush=True)
_imgs, _msk = next(iter(train_loader))
print(f"  batch {tuple(_imgs.shape)} | moving to {device} ...", flush=True)
_imgs, _msk = _imgs.to(device), _msk.to(device)
print("  forward pass ...", flush=True)
_loss = loss_fn(model(_imgs), _msk)
print("  backward pass ...", flush=True)
_loss.backward()
model.zero_grad()
print(f"  OK (loss {_loss.item():.3f})", flush=True)


# %% 8. Train
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
best_path = OUT_DIR / f"{ARCH.lower()}_{ENCODER}_best.pt"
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

    val_dice = summarize(val_loader, Y_val, 0.5, 0, tta=False)["dice"].mean()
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
ep = range(1, len(history["train_loss"]) + 1)
a1.plot(ep, history["train_loss"], "o-"); a1.set_title("Train loss (BCE + Dice)"); a1.set_xlabel("epoch")
a2.plot(ep, history["val_dice"], "o-", color="tab:green"); a2.set_title("Validation Dice"); a2.set_xlabel("epoch")
fig.suptitle(ARCH)
plt.tight_layout(); plt.savefig(OUT_DIR / "training_curves.png", dpi=130); plt.show()


# %% 9. Tune threshold and minimum-area filter on validation
model.load_state_dict(torch.load(best_path, map_location=device))
val_probs = np.concatenate(list(iter_probs(val_loader, tta=True)))

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
min_areas = [0, 250, 500, 750, 1000, 1250, 1500, 2000]   # pixels at 224x320
scores = np.array([[dice_per_image(postprocess(val_probs, t, a), Y_val).mean()
                    for a in min_areas] for t in thresholds])
bi, bj = np.unravel_index(scores.argmax(), scores.shape)
BEST_T, BEST_AREA = thresholds[bi], min_areas[bj]
del val_probs
print(f"No post-processing (t=0.5, area=0): {scores[thresholds.index(0.5), 0]:.4f}")
print(f"Best: threshold={BEST_T}, min_area={BEST_AREA} -> val Dice {scores[bi, bj]:.4f}")

plt.figure(figsize=(8, 4))
plt.imshow(scores, cmap="viridis", aspect="auto")
plt.xticks(range(len(min_areas)), min_areas); plt.yticks(range(len(thresholds)), thresholds)
plt.xlabel("min area (pixels)"); plt.ylabel("threshold"); plt.colorbar(label="val Dice")
plt.title(f"{ARCH}: post-processing search"); plt.tight_layout(); plt.show()


# %% 10. Final metrics on train, validation and test
results = {
    "Train": summarize(train_eval_loader, Y[tr_idx], BEST_T, BEST_AREA),
    "Validation": summarize(val_loader, Y[va_idx], BEST_T, BEST_AREA),
    "Test": summarize(test_loader, Y[te_idx], BEST_T, BEST_AREA),
}
metrics = pd.DataFrame({
    name: {"Dice": r["dice"].mean(), **classification_metrics(r["y_true"], r["y_pred"], r["y_score"])}
    for name, r in results.items()
}).T
metrics.index.name = "Split"
print(f"\n{ARCH}  (threshold {BEST_T}, min area {BEST_AREA})")
print(metrics.round(4).to_string())
metrics.round(4).to_csv(OUT_DIR / f"metrics_{ARCH.lower()}.csv")
print(f"\nSaved metrics to {OUT_DIR / f'metrics_{ARCH.lower()}.csv'}")


# %% 11. Confusion matrices and ROC curves
plot_confusion_matrices(results, f"{ARCH}: nerve present?",
                        save_path=OUT_DIR / f"confusion_matrices_{ARCH.lower()}.png")
plot_roc_curves(results, f"{ARCH}: ROC curves",
                save_path=OUT_DIR / f"roc_curves_{ARCH.lower()}.png")


# %% 12. Example test predictions
r = results["Test"]
X_te, Y_te = X[te_idx], Y[te_idx]
has = r["y_true"] == 1
pick = np.concatenate([np.where(has)[0][:4], np.where(~has)[0][:2]])
batch = torch.from_numpy(((X_te[pick].astype(np.float32) / 255.0 - MEAN) / STD)[:, None]).float()
model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(batch.to(device)))[:, 0].float().cpu().numpy()
preds = postprocess(probs, BEST_T, BEST_AREA)
fig, axes = plt.subplots(1, len(pick), figsize=(3 * len(pick), 3.5))
for ax, k, pr in zip(axes, pick, preds):
    ax.imshow(X_te[k], cmap="gray")
    if Y_te[k].any():
        ax.contour(Y_te[k], colors="lime", linewidths=1)
    if pr.any():
        ax.contour(pr, colors="red", linewidths=1)
    ax.set_title(f"Dice {r['dice'][k]:.2f}"); ax.axis("off")
plt.suptitle(f"{ARCH} on test patients: green = truth, red = prediction")
plt.tight_layout(); plt.show()


# %% 13. (Optional) Kaggle submission for the unlabeled test folder
if MAKE_SUBMISSION:
    kaggle_loader = DataLoader(NerveDataset(X_test), batch_size=BATCH_SIZE,
                               shuffle=False, num_workers=0)
    scale = (ORIG_H * ORIG_W) / (IMG_H * IMG_W)
    rows, start = [], 0
    for p in tqdm(iter_probs(kaggle_loader, tta=True), total=len(kaggle_loader), desc="Kaggle test"):
        for prob in p:
            full = cv2.resize(prob, (ORIG_W, ORIG_H), interpolation=cv2.INTER_LINEAR) > BEST_T
            if full.sum() < BEST_AREA * scale:
                full[:] = False
            rows.append((int(test_ids[start]), rle_encode(full) if full.any() else ""))
            start += 1
    sub = pd.DataFrame(rows, columns=["img", "pixels"]).sort_values("img")
    sub_path = OUT_DIR / f"submission_{ARCH.lower()}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"Wrote {sub_path}: {len(sub)} rows, {(sub.pixels != '').mean():.1%} with a predicted nerve")
