# %% [markdown]
# # Method 3: Vision-transformer segmentation (SwinUNETR / UNETR), adapted from 3D to 2D
#
# **Code:** https://github.com/mahsaama/ViT3D-BrainTumorSegmentation (BraTS 2020, MONAI)
#
# **What the method does.** The repo compares two transformer-encoder U-shaped networks from
# MONAI against a convolutional U-Net:
# * **SwinUNETR** (the repo default): a hierarchical Swin Transformer encoder with shifted-window
#   self-attention, joined by skip connections to a CNN decoder.
# * **UNETR**: a plain ViT encoder (16 x 16 patches, 768-d embeddings, 12 heads, 12 layers)
#   whose intermediate token maps are reshaped and decoded by a CNN.
# * **UNet**: MONAI's residual U-Net, as a baseline.
#
# Self-attention gives every patch a global receptive field. In ultrasound, where the
# nerve is often recognised from surrounding anatomy (vessels, muscle), that global context
# helps.
#
# **Training recipe from the repo's `scripts/main.py`, kept here:** Focal loss (gamma = 1),
# AdamW (lr 1e-4, weight decay 1e-5), 1 warm-up epoch then cosine annealing stepped per epoch,
# sigmoid with a 0.6 threshold for validation, MONAI `DiceMetric` (background included,
# mean reduction, NaN for empty masks ignored), best checkpoint saved as
# `best_metric_model.pth`. Repo model settings: SwinUNETR feature_size 48, depths (1,1,1,1),
# gradient checkpointing; UNETR hidden 768, MLP 3072, 12 heads, perceptron embedding,
# instance norm, residual blocks; UNet channels 16 to 256, 2 residual units.
#
# **Adapted for this dataset:** `spatial_dims=2` (the Kaggle images are 2D), 1 input channel
# (grayscale), 1 output channel (nerve), 224 x 224 input, and training from scratch because the
# repo's pretrained weights are 3D. Model selection uses Kaggle-style Dice. MONAI's Dice ignores
# empty ground-truth masks and so never penalises false positives on the ~60 % of images
# without a nerve.
#
# **Measures reported:** MONAI Dice (positive images), mean IoU, 95th-percentile Hausdorff
# distance (HD95), plus the shared set: Kaggle mean Dice, IoU, VOE, Dice for cases > 0.5,
# detection rate, pixel accuracy, precision, recall, specificity, pixel AUC, and image-level
# nerve-presence accuracy, precision, recall, F1 and AUC.

# %% [markdown]
# ## 0. Setup
# Install once, in the Spyder/IPython console (installs into the Python Spyder runs on):
#     %pip install monai einops
# (`torch`, `opencv-python`, `scikit-learn`, `pandas` and `matplotlib` are also needed.)
# On a Mac with Apple silicon, the Apple GPU (MPS) is used automatically.
# (MONAI >= 1.0 recommended; the model builders below adapt to older and newer argument names.)

# %%
import os, sys, faulthandler
# --- macOS stability: set BEFORE importing torch / cv2 ---
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")       # avoid the duplicate-OpenMP crash
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # run any op MPS lacks on the CPU
os.environ.setdefault("OMP_NUM_THREADS", "4")
try:
    faulthandler.enable()   # if the kernel crashes, print where it happened
except Exception:
    pass
if "tensorflow" in sys.modules:
    print("WARNING: TensorFlow is loaded in this kernel (from Method 1/2). Restart the kernel "
          "before running this file - TensorFlow and PyTorch in one process can crash on macOS.")

import torch                 # import torch before cv2/OpenCV
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import glob, random, time, math, inspect, platform
import numpy as np
import pandas as pd
import cv2
cv2.setNumThreads(0)         # stop OpenCV's thread pool fighting PyTorch's
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
try:
    import monai
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "MONAI is not installed in this Python. In the Spyder/IPython console run:\n"
        "    %pip install monai einops\nthen restart the kernel and run this file again.") from e
from monai.networks.nets import SwinUNETR, UNETR, UNet
from monai.losses import FocalLoss, DiceLoss, DiceFocalLoss
from monai.metrics import DiceMetric, MeanIoU, HausdorffDistanceMetric

# %%
# ---------------- configuration ----------------
DATA_DIR = "."   # the notebook sits in ultrasound-nerve-segmentation/, next to train/ and test/
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
OUT_DIR = "./outputs_m3"   # checkpoints, metrics and submissions are saved here
os.makedirs(OUT_DIR, exist_ok=True)
assert os.path.isdir(TRAIN_DIR), (
    f"train/ not found in {os.path.abspath(DATA_DIR)}. Start Jupyter from the "
    "ultrasound-nerve-segmentation folder, or set DATA_DIR to that folder.")

SEED = 42
MODEL_NAME = "swinunetr"     # "swinunetr" (repo default) | "unetr" | "unet"
IMG_SIZE = 224               # divisible by 32 (SwinUNETR) and by 16 (UNETR patches)
BATCH_SIZE = 16
EPOCHS = 60                  # the repo default of 5 is far too few when training from scratch in 2D
WARMUP_EPOCHS = 1            # repo: 1 warm-up epoch
LR, WEIGHT_DECAY = 1e-4, 1e-5   # repo: AdamW
LOSS = "focal"               # repo: FocalLoss(gamma=1); "dicefocal" often trains faster here
VAL_THRESHOLD = 0.6          # repo: sigmoid > 0.6
SWIN_DEPTHS = (1, 1, 1, 1)   # repo setting (MONAI default is (2, 2, 2, 2))
FEATURE_SIZE = 48            # repo setting
USE_AMP = True
NUM_WORKERS = 0              # 0 is safest in Spyder/Jupyter on macOS and Windows (worker processes can't re-import the notebook)
MAKE_SUBMISSION = True

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = torch.device("mps")    # Apple-silicon GPU
else:
    device = torch.device("cpu")
AMP_DEVICE = "cuda" if device.type == "cuda" else "cpu"   # mixed precision only on CUDA
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
if device.type != "cuda":
    BATCH_SIZE = min(BATCH_SIZE, 4)   # smaller batches on CPU / Apple GPU to keep memory down
print("torch", torch.__version__, "| MONAI", monai.__version__, "| device", device,
      "| CPU arch", platform.machine(), "| batch", BATCH_SIZE)
if sys.platform == "darwin" and platform.machine() == "x86_64":
    print("NOTE: this Python is an Intel (x86_64) build. On an Apple-silicon Mac it runs under "
          "Rosetta, without the GPU, and much more slowly. An arm64 Python/conda would be faster.")

# %% [markdown]
# ## Shared utilities: dataset index, patient-wise split, evaluation, submission
# All three notebooks share this block word for word, so their results can be compared
# directly. Two choices here are deliberate:
# * **Patient-wise split.** File names are `<subject>_<image>.tif`, and frames from one
#   subject look nearly identical. A random split would leak them between train and test,
#   so subjects are split instead (about 70 / 15 / 15 %).
# * **Evaluation at the original 420 x 580 resolution** with the Kaggle Dice convention:
#   when both the prediction and the ground truth are empty, the Dice is 1.

# %%
ORIG_H, ORIG_W = 420, 580


def read_gray(path):
    """Read a .tif as uint8 grayscale (cv2 first, PIL as a fallback)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = np.array(Image.open(path).convert("L"))
    return img


def index_dataset(train_dir):
    """One row per training image: paths, subject id, image id, has_nerve."""
    rows = []
    for p in sorted(glob.glob(os.path.join(train_dir, "*.tif"))):
        name = os.path.basename(p)
        if name.endswith("_mask.tif"):
            continue
        stem = name[:-4]
        subj, idx = stem.split("_")
        rows.append(dict(image=p, mask=os.path.join(train_dir, stem + "_mask.tif"),
                         subject=int(subj), img_id=int(idx)))
    if not rows:
        raise FileNotFoundError(f"No .tif images found in {train_dir}. Check DATA_DIR.")
    df = pd.DataFrame(rows)
    df["has_nerve"] = [read_gray(m).max() > 0 for m in df["mask"]]
    return df


def patient_split(df, val_frac=0.15, test_frac=0.15, seed=42):
    """Assign whole subjects to train / val / test."""
    subjects = np.array(sorted(df.subject.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n = len(subjects)
    n_test, n_val = max(1, round(n * test_frac)), max(1, round(n * val_frac))
    test_s, val_s = set(subjects[:n_test]), set(subjects[n_test:n_test + n_val])
    df = df.copy()
    df["split"] = np.where(df.subject.isin(test_s), "test",
                           np.where(df.subject.isin(val_s), "val", "train"))
    return df


def load_full_res_masks(mask_paths):
    """Ground-truth masks at the original resolution, as bool arrays."""
    return [read_gray(p) > 0 for p in mask_paths]


def to_full_res(prob):
    """Upsample a probability map from model resolution to 420 x 580."""
    return cv2.resize(np.asarray(prob, dtype=np.float32), (ORIG_W, ORIG_H),
                      interpolation=cv2.INTER_LINEAR)


def postprocess(binary, min_area=0, keep_largest=True):
    """Keep the largest connected component (a nerve is one structure), then drop the
    whole mask if it is smaller than min_area pixels. This cuts false positives on the
    many images that contain no nerve."""
    binary = binary.astype(np.uint8)
    if keep_largest and binary.any():
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if n > 2:
            k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            binary = (lab == k).astype(np.uint8)
    if binary.sum() < min_area:
        binary[:] = 0
    return binary.astype(bool)


def dice_iou(pred, gt):
    """Per-image Dice and IoU; both empty -> 1 (Kaggle convention)."""
    inter = np.logical_and(pred, gt).sum()
    ps, gs = pred.sum(), gt.sum()
    if ps + gs == 0:
        return 1.0, 1.0
    return 2.0 * inter / (ps + gs), inter / (ps + gs - inter)


def centroid_inside(pred, gt):
    """Detection criterion from Byra et al. (2020): the centroid of the predicted
    region falls inside the manual region."""
    ys, xs = np.nonzero(pred)
    if len(ys) == 0:
        return False
    cy, cx = int(round(ys.mean())), int(round(xs.mean()))
    return bool(gt[cy, cx])


def tune_postprocessing(probs, gts, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7),
                        min_areas=(0, 500, 1000, 2000, 3000, 4000, 5000, 6000),
                        keep_largest=True):
    """Grid-search threshold and min_area on the VALIDATION set for mean Kaggle Dice."""
    scores = np.zeros((len(thresholds), len(min_areas)))
    for prob, gt in zip(probs, gts):
        full = to_full_res(prob)
        for i, t in enumerate(thresholds):
            base = postprocess(full > t, 0, keep_largest)
            area = base.sum()
            for j, a in enumerate(min_areas):
                pred = base if area >= a else np.zeros_like(base)
                scores[i, j] += dice_iou(pred, gt)[0]
    scores /= len(probs)
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    table = pd.DataFrame(scores, index=[f"thr={t}" for t in thresholds],
                         columns=[f"min_area={a}" for a in min_areas])
    return float(thresholds[i]), int(min_areas[j]), table


def evaluate_segmentation(probs, gts, thr=0.5, min_area=0, keep_largest=True,
                          n_auc_pixels_per_image=4000, seed=0):
    """Compute every segmentation measure used across the three notebooks.

    probs : list/array of probability maps at model resolution (H, W)
    gts   : list of bool ground-truth masks at 420 x 580
    Returns (summary dict, per-image DataFrame).
    """
    rng = np.random.default_rng(seed)
    rows, auc_y, auc_s = [], [], []
    tp = fp = fn = tn = 0
    for k, (prob, gt) in enumerate(zip(probs, gts)):
        full = to_full_res(prob)
        pred = postprocess(full > thr, min_area, keep_largest)
        d, j = dice_iou(pred, gt)
        tp_i = np.logical_and(pred, gt).sum()
        fp_i = np.logical_and(pred, ~gt).sum()
        fn_i = np.logical_and(~pred, gt).sum()
        tp += tp_i; fp += fp_i; fn += fn_i; tn += gt.size - tp_i - fp_i - fn_i
        idx = rng.integers(0, gt.size, n_auc_pixels_per_image)
        auc_y.append(gt.ravel()[idx]); auc_s.append(full.ravel()[idx])
        rows.append(dict(i=k, gt_present=bool(gt.any()), pred_present=bool(pred.any()),
                         max_prob=float(full.max()), gt_area=int(gt.sum()),
                         pred_area=int(pred.sum()), dice=d, iou=j,
                         detected=centroid_inside(pred, gt) if gt.any() else np.nan))
    per = pd.DataFrame(rows)
    pos = per[per.gt_present]
    auc_y, auc_s = np.concatenate(auc_y), np.concatenate(auc_s)
    eps = 1e-9
    m = {
        # --- overlap measures ---
        "dice_kaggle_mean": per.dice.mean(),            # competition metric
        "iou_mean": per.iou.mean(),
        "voe_mean": 1 - per.iou.mean(),                 # volume overlap error
        "dice_positive_images": pos.dice.mean(),        # nerve-present images only
        "iou_positive_images": pos.iou.mean(),
        "dice_positive_where_gt_0.5": pos.dice[pos.dice > 0.5].mean(),
        "frac_positive_with_dice_gt_0.5": (pos.dice > 0.5).mean(),
        "detection_rate": pos.detected.astype(float).mean(),
        # --- pixel-level measures ---
        "pixel_accuracy": (tp + tn) / (tp + tn + fp + fn),
        "pixel_precision": tp / (tp + fp + eps),
        "pixel_recall_sensitivity": tp / (tp + fn + eps),
        "pixel_specificity": tn / (tn + fp + eps),
        "pixel_auc": roc_auc_score(auc_y, auc_s) if auc_y.any() else np.nan,
        # --- image-level "is a nerve present?" measures ---
        "presence_accuracy": (per.gt_present == per.pred_present).mean(),
        "presence_precision": precision_score(per.gt_present, per.pred_present, zero_division=0),
        "presence_recall": recall_score(per.gt_present, per.pred_present, zero_division=0),
        "presence_f1": f1_score(per.gt_present, per.pred_present, zero_division=0),
        "presence_auc_maxprob": roc_auc_score(per.gt_present, per.max_prob)
        if per.gt_present.nunique() == 2 else np.nan,
        "false_positive_rate_empty_images": per[~per.gt_present].pred_present.mean(),
    }
    return m, per


def print_metrics(m, title="Metrics"):
    print(f"\n{title}\n" + "-" * len(title))
    for k, v in m.items():
        print(f"{k:38s} {v:.4f}")


def rle_encode(mask):
    """Kaggle run-length encoding: column-major order, 1-indexed, 'start length' pairs."""
    pixels = np.concatenate([[0], mask.T.flatten().astype(np.uint8), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def show_examples(images, gts, probs, thr, min_area, n=6, title="", seed=0):
    """Overlay ground truth (green) and prediction (red) on a few positive examples."""
    rng = np.random.default_rng(seed)
    pos_idx = [i for i, g in enumerate(gts) if g.any()]
    pick = rng.choice(pos_idx, size=min(n, len(pos_idx)), replace=False)
    fig, axes = plt.subplots(1, len(pick), figsize=(3.2 * len(pick), 3))
    for ax, i in zip(np.atleast_1d(axes), pick):
        img = cv2.resize(images[i], (ORIG_W, ORIG_H)) if images[i].shape != (ORIG_H, ORIG_W) else images[i]
        pred = postprocess(to_full_res(probs[i]) > thr, min_area)
        d = dice_iou(pred, gts[i])[0]
        ax.imshow(img, cmap="gray")
        ax.contour(gts[i], colors="lime", linewidths=1)
        if pred.any():
            ax.contour(pred, colors="red", linewidths=1)
        ax.set_title(f"Dice {d:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(title + "  (green = ground truth, red = prediction)", fontsize=10)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 1. Data

# %%
df = patient_split(index_dataset(TRAIN_DIR), seed=SEED)
print(df.groupby("split").agg(images=("image", "size"), subjects=("subject", "nunique"),
                              frac_with_nerve=("has_nerve", "mean")))


def load_resized(paths, masks=None):
    X = np.zeros((len(paths), IMG_SIZE, IMG_SIZE), np.uint8)
    Y = None if masks is None else np.zeros_like(X)
    for i, p in enumerate(paths):
        X[i] = cv2.resize(read_gray(p), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        if masks is not None:
            m = (read_gray(masks[i]) > 0).astype(np.uint8)
            Y[i] = cv2.resize(m, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    return X, Y


splits = {s: df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"]}
data = {s: load_resized(d.image.tolist(), d["mask"].tolist()) for s, d in splits.items()}
MEAN, STD = data["train"][0].mean() / 255.0, data["train"][0].std() / 255.0
print(f"intensity mean {MEAN:.3f}, std {STD:.3f}")


class NerveDataset(Dataset):
    def __init__(self, X, Y=None, training=False):
        self.X, self.Y, self.training = X, Y, training

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].astype(np.float32) / 255.0
        y = None if self.Y is None else self.Y[i].astype(np.float32)
        if self.training:
            if random.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if random.random() < 0.5:   # small rotation / scaling
                M = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2),
                                            random.uniform(-10, 10), random.uniform(0.9, 1.1))
                x = cv2.warpAffine(np.ascontiguousarray(x), M, (IMG_SIZE, IMG_SIZE),
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                y = cv2.warpAffine(np.ascontiguousarray(y), M, (IMG_SIZE, IMG_SIZE),
                                   flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
            x = x * random.uniform(0.85, 1.15) + random.uniform(-0.06, 0.06)
            if random.random() < 0.3:
                x = x + np.random.normal(0, random.uniform(0, 0.04), x.shape)
        x = ((np.clip(x, 0, 1) - MEAN) / STD).astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(x))[None]
        if y is None:
            return x
        return x, torch.from_numpy(np.ascontiguousarray(y))[None]


train_loader = DataLoader(NerveDataset(*data["train"], training=True), batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=NUM_WORKERS, drop_last=True,
                          pin_memory=device.type == "cuda")

# %% [markdown]
# ## 2. Models (2D versions of the repo's networks)
# MONAI renamed some arguments between versions (`img_size` was deprecated for SwinUNETR, and
# `pos_embed` became `proj_type` for UNETR), so `_kw` passes only the arguments the installed
# version accepts.

# %%
def _kw(cls, **kw):
    params = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in kw.items() if k in params}


def build_model(name):
    if name == "swinunetr":
        return SwinUNETR(**_kw(SwinUNETR, img_size=(IMG_SIZE, IMG_SIZE), in_channels=1,
                               out_channels=1, feature_size=FEATURE_SIZE, depths=SWIN_DEPTHS,
                               drop_rate=0.0, attn_drop_rate=0.0, dropout_path_rate=0.0,
                               use_checkpoint=True, spatial_dims=2))
    if name == "unetr":
        params = inspect.signature(UNETR.__init__).parameters
        embed = {"proj_type": "perceptron"} if "proj_type" in params else {"pos_embed": "perceptron"}
        return UNETR(in_channels=1, out_channels=1, img_size=(IMG_SIZE, IMG_SIZE),
                     feature_size=FEATURE_SIZE, hidden_size=768, mlp_dim=3072, num_heads=12,
                     norm_name="instance", res_block=True, dropout_rate=0.0, spatial_dims=2,
                     **embed)
    if name == "unet":
        return UNet(spatial_dims=2, in_channels=1, out_channels=1,
                    channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2)
    raise ValueError(name)


print("building model...", flush=True)
model = build_model(MODEL_NAME).to(device)
print(f"{MODEL_NAME}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")
print("test forward pass...", flush=True)
with torch.no_grad():   # shape sanity check
    print("output shape:", model(torch.zeros(1, 1, IMG_SIZE, IMG_SIZE, device=device)).shape)

# %% [markdown]
# ## 3. Loss, optimiser, warm-up + cosine schedule

# %%
def build_loss(name):
    if name == "focal":
        return FocalLoss(**_kw(FocalLoss, gamma=1.0, include_background=True, use_softmax=False))
    if name == "dice":
        return DiceLoss(sigmoid=True)
    if name == "dicefocal":
        return DiceFocalLoss(**_kw(DiceFocalLoss, sigmoid=True, gamma=1.0))
    raise ValueError(name)


loss_fn = build_loss(LOSS)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


def warmup_cosine(epoch):
    """Linear warm-up for WARMUP_EPOCHS, then cosine annealing to 0 (stepped per epoch)."""
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / (WARMUP_EPOCHS + 1)
    t = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
    return 0.5 * (1 + math.cos(math.pi * t))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine)
amp = USE_AMP and device.type == "cuda"
try:
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
except (AttributeError, TypeError):
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

# %% [markdown]
# ## 4. Training
# Each epoch logs the training loss, MONAI Dice at threshold 0.6 (as in the repo), and the
# Kaggle-style Dice at model resolution. The best Kaggle-style Dice is checkpointed.

# %%
@torch.no_grad()
def predict_probs(X, bs=32, tta=True):
    """Sigmoid probabilities at model resolution; optional horizontal-flip TTA."""
    model.eval()
    loader = DataLoader(NerveDataset(X), batch_size=bs, shuffle=False)
    out = []
    for x in loader:
        x = x.to(device)
        with torch.autocast(device_type=AMP_DEVICE, enabled=amp):
            p = torch.sigmoid(model(x).float())
            if tta:
                p = 0.5 * (p + torch.sigmoid(model(torch.flip(x, [-1])).float()).flip(-1))
        out.append(p[:, 0].cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def val_scores(probs, Y, thr=VAL_THRESHOLD):
    pred = torch.from_numpy(probs.astype(np.float32) > thr)[:, None].float()
    gt = torch.from_numpy(Y)[:, None].float()
    dm = DiceMetric(include_background=True, reduction="mean")   # NaN for empty GT, ignored
    dm(pred, gt)
    monai_dice = dm.aggregate().item()
    kaggle = np.mean([dice_iou(p[0].numpy() > 0, g[0].numpy() > 0)[0] for p, g in zip(pred, gt)])
    return monai_dice, kaggle


best_path = os.path.join(OUT_DIR, f"best_metric_model_{MODEL_NAME}.pth")
log, best = [], -1.0
print("starting training...", flush=True)
for epoch in range(EPOCHS):
    model.train(); t0 = time.time(); losses = []
    for x, y in train_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=AMP_DEVICE, enabled=amp):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update()
        losses.append(loss.item())
    scheduler.step()
    vp = predict_probs(data["val"][0], tta=False)
    md, kd = val_scores(vp, data["val"][1])
    log.append(dict(epoch=epoch + 1, loss=np.mean(losses), val_monai_dice=md,
                    val_kaggle_dice=kd, lr=optimizer.param_groups[0]["lr"]))
    flag = ""
    if kd > best:
        best = kd; torch.save(model.state_dict(), best_path); flag = "  * saved"
    print(f"epoch {epoch + 1:3d} | loss {np.mean(losses):.4f} | val MONAI Dice {md:.4f} | "
          f"val Kaggle Dice {kd:.4f} | {time.time() - t0:.0f}s{flag}")

log = pd.DataFrame(log); log.to_csv(os.path.join(OUT_DIR, f"{MODEL_NAME}_log.csv"), index=False)
model.load_state_dict(torch.load(best_path, map_location=device))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
log.plot(x="epoch", y="loss", ax=ax[0], title=f"{LOSS} loss")
log.plot(x="epoch", y=["val_monai_dice", "val_kaggle_dice"], ax=ax[1], title="validation Dice")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Tune post-processing on validation, then evaluate on the held-out test subjects

# %%
val_probs, test_probs = predict_probs(data["val"][0]), predict_probs(data["test"][0])
val_gts = load_full_res_masks(splits["val"]["mask"])
test_gts = load_full_res_masks(splits["test"]["mask"])

THR, MIN_AREA, grid = tune_postprocessing(val_probs, val_gts)
print(f"chosen threshold={THR}, min_area={MIN_AREA}")
print(grid.round(4))

metrics, per_image = evaluate_segmentation(test_probs, test_gts, THR, MIN_AREA)

# MONAI metrics at the original 420 x 580 resolution, on the post-processed predictions
preds_full = np.stack([postprocess(to_full_res(p) > THR, MIN_AREA) for p in test_probs])
gts_full = np.stack(test_gts)
dice_m = DiceMetric(include_background=True, reduction="mean")
iou_m = MeanIoU(include_background=True, reduction="mean")
hd_m = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="mean")
both = preds_full.reshape(len(preds_full), -1).any(1) & gts_full.reshape(len(gts_full), -1).any(1)
for k in range(0, len(preds_full), 64):
    p = torch.from_numpy(preds_full[k:k + 64])[:, None].float()
    g = torch.from_numpy(gts_full[k:k + 64])[:, None].float()
    dice_m(p, g); iou_m(p, g)
    sel = torch.from_numpy(both[k:k + 64])
    if sel.any():
        hd_m(p[sel], g[sel])
metrics.update({"monai_dice (GT-positive images)": dice_m.aggregate().item(),
                "monai_mean_iou (GT-positive images)": iou_m.aggregate().item(),
                "hd95_pixels (both non-empty)": hd_m.aggregate().item() if both.any() else np.nan})

print_metrics(metrics, f"{MODEL_NAME} test set (tuned post-processing)")
pd.Series(metrics).to_csv(os.path.join(OUT_DIR, f"{MODEL_NAME}_test_metrics.csv"))

test_imgs = [read_gray(p) for p in splits["test"].image]
show_examples(test_imgs, test_gts, test_probs, THR, MIN_AREA, title=MODEL_NAME)

# %% [markdown]
# ## 6. Kaggle submission (optional)

# %%
if MAKE_SUBMISSION and os.path.isdir(TEST_DIR):
    test_files = sorted(glob.glob(os.path.join(TEST_DIR, "*.tif")),
                        key=lambda p: int(os.path.basename(p)[:-4]))
    rows = []
    for k in range(0, len(test_files), 256):
        chunk = test_files[k:k + 256]
        X, _ = load_resized(chunk)
        for p, prob in zip(chunk, predict_probs(X)):
            mask = postprocess(to_full_res(prob) > THR, MIN_AREA)
            rows.append((int(os.path.basename(p)[:-4]), rle_encode(mask)))
    sub = pd.DataFrame(rows, columns=["img", "pixels"]).sort_values("img")
    sub.to_csv(os.path.join(OUT_DIR, f"submission_{MODEL_NAME}.csv"), index=False)
    print("submission written:", len(sub), "rows")
