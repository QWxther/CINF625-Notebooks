"""
CNN classifier for the Kaggle Ultrasound Nerve Segmentation data
=================================================================

Task: predict whether an ultrasound image CONTAINS the brachial plexus nerve
(label 1 = its mask is non-empty, 0 = empty mask). About 41% of images have a nerve.

Kaggle's own test images have no labels, so the labeled training images are
split BY PATIENT into three groups (patients never appear in more than one):
    train      (33 patients)  - used to fit the model
    validation ( 7 patients)  - used to pick the best epoch and decision threshold
    test       ( 7 patients)  - touched only once, at the end, for the final scores

Reported for train, validation and test:
    Accuracy, F1, ROC AUC, Cohen's Kappa  + confusion matrices and ROC curves

Run cell by cell in Spyder (Shift+Enter on each "# %%") or the whole file with F5.
Restart the kernel first so the MPS setting in cell 1 takes effect.

Expected layout:
    ~/Desktop/CINF625/ultrasound-nerve-segmentation/
        train/   1_1.tif, 1_1_mask.tif, ...
        train_masks.csv   (optional, used for a label sanity check)
"""

# %% 1. Settings  -- edit these
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must be set before importing torch

from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "CINF625" / "ultrasound-nerve-segmentation"
TRAIN_DIR = DATA_DIR / "train"
OUT_DIR = DATA_DIR / "outputs_cnn"
OUT_DIR.mkdir(exist_ok=True)

IMG_H, IMG_W = 160, 224        # resized from 420x580 (keeps the aspect ratio)
MODEL_NAME = "simple"          # "simple" = CNN built from scratch below
                               # "resnet18" = ImageNet-pretrained ResNet18 (usually scores higher)
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3                      # use 3e-4 for "resnet18"
N_VAL_PATIENTS = 7
N_TEST_PATIENTS = 7
THRESHOLD = None               # None = choose the threshold that maximizes F1 on validation;
                               # or set a number such as 0.5
SEED = 42
QUICK_TEST = False             # True = small subset + 1 epoch, just to check it runs
DEVICE = "auto"                # "auto" (Apple GPU if available), "mps", or "cpu"


# %% 2. Imports and device
# If Python crashes hard (segmentation fault), the line it died on is written to this log
import faulthandler
_crash_log = open(OUT_DIR / "crash_log.txt", "w")
faulthandler.enable(file=_crash_log, all_threads=True)

import time
import numpy as np

# Import torch BEFORE OpenCV: on macOS both ship their own OpenMP library,
# and loading OpenCV's first is a known cause of segmentation faults.
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import cv2
cv2.setNumThreads(0)           # stop OpenCV's thread pool competing with PyTorch's
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, cohen_kappa_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve)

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
print(f"PyTorch {torch.__version__} | device: {device}")
assert TRAIN_DIR.is_dir(), f"Can't find {TRAIN_DIR}"


# %% 3. Helper functions (loading, metrics, plots)
def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Could not read {path}")
    return img


def load_train(train_dir):
    """Resized images (uint8), labels (1 = nerve present), subject ids, image ids."""
    files = [p for p in train_dir.glob("*.tif") if not p.stem.endswith("_mask")]
    files.sort(key=lambda p: tuple(int(x) for x in p.stem.split("_")))
    n = len(files)
    images = np.empty((n, IMG_H, IMG_W), np.uint8)
    labels = np.empty(n, np.int64)
    subjects = np.empty(n, int)
    img_ids = np.empty(n, int)
    for i, p in enumerate(tqdm(files, desc="loading images")):
        subjects[i], img_ids[i] = (int(x) for x in p.stem.split("_"))
        images[i] = cv2.resize(read_gray(p), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        labels[i] = int(read_gray(p.with_name(p.stem + "_mask.tif")).any())
    return images, labels, subjects, img_ids


def compute_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "Kappa": cohen_kappa_score(y_true, y_pred),
    }


def best_f1_threshold(y_true, y_prob):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def plot_confusion_matrices(results, threshold, save_path=None):
    """results: dict split_name -> (y_true, y_prob). Shows counts and row percentages."""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.5))
    axes = np.atleast_1d(axes)
    for ax, (name, (y_true, y_prob)) in zip(axes, results.items()):
        y_pred = (y_prob >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        disp = ConfusionMatrixDisplay(cm, display_labels=["No nerve", "Nerve"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        for r in range(2):
            for c in range(2):
                disp.text_[r, c].set_text(f"{cm[r, c]}\n({pct[r, c]:.0%})")
        acc = (y_pred == y_true).mean()
        ax.set_title(f"{name}  (n={len(y_true)}, acc={acc:.3f})")
    fig.suptitle(f"Confusion matrices  -  threshold = {threshold:.2f}\n"
                 "(percentages are of each true class / row)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=130)
    plt.show()


def plot_roc_curves(results, save_path=None):
    plt.figure(figsize=(5.5, 5))
    for name, (y_true, y_prob) in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, y_prob):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves"); plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=130)
    plt.show()


# %% 4. Load data (cached after the first run)
cache = OUT_DIR / f"cache_cls_{IMG_H}x{IMG_W}.npz"
if cache.exists():
    d = np.load(cache)
    X, y, subjects, img_ids = d["X"], d["y"], d["subjects"], d["img_ids"]
    print("Loaded cached arrays from", cache)
else:
    X, y, subjects, img_ids = load_train(TRAIN_DIR)
    np.savez(cache, X=X, y=y, subjects=subjects, img_ids=img_ids)
    print("Saved cache to", cache)
print(f"{len(y)} images from {len(np.unique(subjects))} patients | nerve present: {y.mean():.1%}")

# Sanity check: labels should agree with train_masks.csv (empty "pixels" = no nerve)
masks_csv = DATA_DIR / "train_masks.csv"
if masks_csv.exists():
    df = pd.read_csv(masks_csv)
    csv_lab = df.set_index(["subject", "img"]).pixels.notna().astype(int)
    ours = pd.Series(y, index=pd.MultiIndex.from_arrays([subjects, img_ids]))
    print("Labels match train_masks.csv:", bool((csv_lab.loc[ours.index].values == ours.values).all()))


# %% 5. Train / validation / test split by patient
rng = np.random.default_rng(SEED)
patients = rng.permutation(np.unique(subjects))
test_pat = patients[:N_TEST_PATIENTS]
val_pat = patients[N_TEST_PATIENTS:N_TEST_PATIENTS + N_VAL_PATIENTS]
split = np.where(np.isin(subjects, test_pat), "test",
                 np.where(np.isin(subjects, val_pat), "val", "train"))
tr_idx, va_idx, te_idx = (np.where(split == s)[0] for s in ["train", "val", "test"])

if QUICK_TEST:
    tr_idx, va_idx, te_idx = tr_idx[:400], va_idx[:150], te_idx[:150]
    EPOCHS = 1

MEAN = X[tr_idx].mean() / 255.0
STD = X[tr_idx].std() / 255.0
for name, idx in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]:
    print(f"{name:5s}: {len(idx):5d} images | nerve present {y[idx].mean():.1%} | "
          f"patients {sorted(np.unique(subjects[idx]).tolist())}")


# %% 6. Dataset and DataLoaders
class NerveClsDataset(Dataset):
    def __init__(self, images, labels, augment=False):
        self.images, self.labels, self.augment = images, labels, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = self.images[i].astype(np.float32) / 255.0
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1]                                   # horizontal flip
            img = img * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05)
            img = np.clip(img, 0, 1)
        img = (img - MEAN) / STD
        return (torch.from_numpy(np.ascontiguousarray(img)[None]).float(),
                torch.tensor(float(self.labels[i])))


def make_loader(idx, augment=False, shuffle=False):
    # num_workers=0: multiprocessing workers misbehave inside Spyder on macOS
    return DataLoader(NerveClsDataset(X[idx], y[idx], augment), batch_size=BATCH_SIZE,
                      shuffle=shuffle, num_workers=0, drop_last=augment)


train_loader = make_loader(tr_idx, augment=True, shuffle=True)
train_eval_loader = make_loader(tr_idx)   # no augmentation, for reporting train metrics
val_loader = make_loader(va_idx)
test_loader = make_loader(te_idx)


# %% 7. Model
class SimpleCNN(nn.Module):
    """4 convolutional blocks -> global average pooling -> 1 output (logit)."""

    def __init__(self):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


def build_resnet18():
    import torchvision
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1")   # downloads on first use
    w = net.conv1.weight.data.sum(dim=1, keepdim=True)          # RGB filters -> grayscale
    net.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
    net.conv1.weight.data = w
    net.fc = nn.Linear(net.fc.in_features, 1)

    class Wrapper(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, x):
            return self.m(x).squeeze(1)
    return Wrapper(net)


model = (SimpleCNN() if MODEL_NAME == "simple" else build_resnet18()).to(device)
print(f"{MODEL_NAME} parameters: {sum(p.numel() for p in model.parameters()):,}")

# Weight the positive class so the model isn't biased toward "no nerve"
pos_weight = torch.tensor((y[tr_idx] == 0).sum() / max((y[tr_idx] == 1).sum(), 1),
                          dtype=torch.float32, device=device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)


@torch.no_grad()
def predict(model, loader):
    """Returns (true labels, predicted probabilities, mean loss)."""
    model.eval()
    probs, labels, losses = [], [], []
    for imgs, lab in loader:
        imgs, lab = imgs.to(device), lab.to(device)
        logits = model(imgs)
        losses.append(criterion(logits, lab).item() * len(lab))
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(lab.cpu().numpy())
    labels, probs = np.concatenate(labels).astype(int), np.concatenate(probs)
    return labels, probs, sum(losses) / len(labels)


# Smoke test: one batch through every step, printing as it goes.
# If the kernel dies here, the last line printed shows which step failed.
print("smoke test: loading one batch ...", flush=True)
_imgs, _lab = next(iter(train_loader))
print(f"  batch {tuple(_imgs.shape)} {_imgs.dtype} | moving to {device} ...", flush=True)
_imgs, _lab = _imgs.to(device), _lab.to(device)
print("  forward pass ...", flush=True)
_loss = criterion(model(_imgs), _lab)
print("  backward pass ...", flush=True)
_loss.backward()
model.zero_grad()
print(f"  OK (loss {_loss.item():.3f})", flush=True)


# %% 8. Train
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
best_path = OUT_DIR / f"cnn_{MODEL_NAME}_best.pt"
history = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "val_auc"]}
best_auc = -1.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    t0, run_loss, correct, seen = time.time(), 0.0, 0, 0
    for imgs, lab in tqdm(train_loader, desc=f"epoch {epoch}/{EPOCHS}", leave=False):
        imgs, lab = imgs.to(device), lab.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, lab)
        loss.backward()
        optimizer.step()
        run_loss += loss.item() * len(lab)
        correct += ((logits > 0).float() == lab).sum().item()
        seen += len(lab)
    scheduler.step()

    yv, pv, val_loss = predict(model, val_loader)
    val_auc = roc_auc_score(yv, pv)
    history["train_loss"].append(run_loss / seen)
    history["train_acc"].append(correct / seen)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(((pv >= 0.5) == yv).mean())
    history["val_auc"].append(val_auc)

    flag = ""
    if val_auc > best_auc:
        best_auc = val_auc
        torch.save(model.state_dict(), best_path)
        flag = "  <- best, saved"
    print(f"epoch {epoch:2d} | train loss {history['train_loss'][-1]:.4f} "
          f"acc {history['train_acc'][-1]:.3f} | val loss {val_loss:.4f} "
          f"acc {history['val_acc'][-1]:.3f} AUC {val_auc:.3f} | {time.time() - t0:.0f}s{flag}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ep = range(1, len(history["train_loss"]) + 1)
axes[0].plot(ep, history["train_loss"], "o-", label="train"); axes[0].plot(ep, history["val_loss"], "o-", label="val")
axes[0].set_title("Loss")
axes[1].plot(ep, history["train_acc"], "o-", label="train"); axes[1].plot(ep, history["val_acc"], "o-", label="val")
axes[1].set_title("Accuracy (threshold 0.5)")
axes[2].plot(ep, history["val_auc"], "o-", color="tab:green", label="val"); axes[2].set_title("Validation AUC")
for ax in axes:
    ax.set_xlabel("epoch"); ax.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "training_curves.png", dpi=130); plt.show()


# %% 9. Evaluate the best model on train, validation and test
model.load_state_dict(torch.load(best_path, map_location=device))
results = {
    "Train": predict(model, train_eval_loader)[:2],
    "Validation": predict(model, val_loader)[:2],
    "Test": predict(model, test_loader)[:2],
}

thr = THRESHOLD if THRESHOLD is not None else best_f1_threshold(*results["Validation"])
print(f"Decision threshold: {thr:.2f}"
      + ("  (chosen on validation to maximize F1)" if THRESHOLD is None else ""))

metrics = pd.DataFrame({name: compute_metrics(yt, yp, thr) for name, (yt, yp) in results.items()}).T
metrics.index.name = "Split"
print("\n" + metrics.round(4).to_string())
metrics.round(4).to_csv(OUT_DIR / f"metrics_{MODEL_NAME}.csv")
print(f"\nSaved metrics to {OUT_DIR / f'metrics_{MODEL_NAME}.csv'}")


# %% 10. Confusion matrices and ROC curves
plot_confusion_matrices(results, thr, save_path=OUT_DIR / f"confusion_matrices_{MODEL_NAME}.png")
plot_roc_curves(results, save_path=OUT_DIR / f"roc_curves_{MODEL_NAME}.png")


# %% 11. Example test images: correct and incorrect predictions
yt, pt = results["Test"]
pred = (pt >= thr).astype(int)
groups = [("True positive", (yt == 1) & (pred == 1)), ("True negative", (yt == 0) & (pred == 0)),
          ("False positive", (yt == 0) & (pred == 1)), ("False negative", (yt == 1) & (pred == 0))]
fig, axes = plt.subplots(len(groups), 4, figsize=(12, 2.6 * len(groups)))
for r, (title, sel) in enumerate(groups):
    picks = np.where(sel)[0][:4]
    for c in range(4):
        ax = axes[r, c]; ax.axis("off")
        if c < len(picks):
            k = picks[c]
            ax.imshow(X[te_idx][k], cmap="gray")
            ax.set_title(f"{title}\np(nerve)={pt[k]:.2f}", fontsize=9)
plt.tight_layout(); plt.show()
