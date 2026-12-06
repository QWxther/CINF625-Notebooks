# %% [markdown]
# # Method 2: ResNet50-U-Net with patch training, temperature scaling and confidence maps
#
# **Paper:** Thomas S.M., Lefevre J.G., Baxter G., Hamilton N.A. *Interpretable deep learning
# systems for multi-class segmentation and classification of non-melanoma skin cancer.*
# Medical Image Analysis 68 (2021) 101915.
# https://www.sciencedirect.com/science/article/abs/pii/S1361841520302796
# **Code:** https://github.com/smthomas-sci/SkinCancerSegmentation
#
# **What the method does.** The paper treats diagnosis as an *interpretable* by-product of
# semantic segmentation:
# 1. A **U-Net with an ImageNet-pretrained ResNet50 encoder** (`ResNet_UNet` in the repo's
#    `seg_models.py`) is trained on **patches** with softmax output and **(class-weighted)
#    categorical cross-entropy**, then fine-tuned with the encoder unlocked.
# 2. The network is calibrated with **temperature scaling**: one scalar T is fitted on
#    validation logits (`08_temperature_scaling.py`).
# 3. **Confidence maps** (`09_confidence_maps.py`) show where the model is unsure.
# 4. **Whole-image classification** is derived from the segmentation. For skin that is cancer
#    vs no cancer; here it is *nerve present vs absent*, which matters a lot for this dataset
#    because more than half of the images contain no nerve.
#
# **Adapted for this dataset:** 2 classes (background, nerve) instead of 12 tissue classes,
# grayscale copied to 3 channels for the ImageNet encoder, 224 x 320 working resolution
# (keeps roughly the 420 x 580 aspect ratio and is divisible by 32), random 160 x 160 patches
# for training, and full-image fully convolutional inference.
#
# **Measures reported** (the first group follows the repo's `06_model_evaluation.py`):
# pixel accuracy, weighted (class-balanced) accuracy, confusion matrix, per-class recall,
# per-class ROC/AUC. Calibration: negative log-likelihood (NLL) and expected calibration
# error (ECE) before and after temperature scaling. Classification: image-level nerve-presence
# accuracy, precision, recall, F1, AUC and confusion matrix. For comparison with the other
# notebooks: Kaggle mean Dice, IoU, VOE, Dice on positive images, and detection rate.

# %% [markdown]
# ## 0. Setup
# `pip install tensorflow opencv-python scikit-learn pandas matplotlib scipy`. Written for
# Keras 3 / TensorFlow 2.16+. The ImageNet weights (~95 MB) are downloaded on first use,
# so an internet connection is needed the first time.

# %%
import os, glob, random, time
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import (roc_auc_score, roc_curve, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

import tensorflow as tf
import keras
from keras import layers
from keras.applications import ResNet50
from keras.applications.resnet50 import preprocess_input

# %%
# ---------------- configuration ----------------
DATA_DIR = "."   # the notebook sits in ultrasound-nerve-segmentation/, next to train/ and test/
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
OUT_DIR = "./outputs_m2"   # checkpoints, metrics and submissions are saved here
os.makedirs(OUT_DIR, exist_ok=True)
assert os.path.isdir(TRAIN_DIR), (
    f"train/ not found in {os.path.abspath(DATA_DIR)}. Start Jupyter from the "
    "ultrasound-nerve-segmentation folder, or set DATA_DIR to that folder.")

SEED = 42
IMG_H, IMG_W = 224, 320        # working resolution (divisible by 32 for ResNet50)
PATCH_TRAINING = True          # paper trains on patches
PATCH = 160                    # patch side (must be divisible by 32)
NUM_CLASSES = 2                # 0 = background, 1 = nerve
USE_CLASS_WEIGHTS = True       # weighted categorical cross-entropy (repo --weight_mod)
BATCH_SIZE = 12
DECODER = "bn"                 # "base" = repo ResNet_UNet (32 filters); "bn" = ResNet_UNet_BN
STAGE1_EPOCHS, STAGE1_LR = 5, 1e-3    # encoder frozen, decoder only (repo layer locking)
STAGE2_EPOCHS, STAGE2_LR = 25, 1e-4   # fine-tune everything
MAKE_SUBMISSION = True

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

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
    X = np.zeros((len(paths), IMG_H, IMG_W), np.uint8)
    Y = None if masks is None else np.zeros_like(X)
    for i, p in enumerate(paths):
        X[i] = cv2.resize(read_gray(p), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        if masks is not None:
            m = (read_gray(masks[i]) > 0).astype(np.uint8)
            Y[i] = cv2.resize(m, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
    return X, Y


splits = {s: df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"]}
data = {s: load_resized(d.image.tolist(), d["mask"].tolist()) for s, d in splits.items()}

# class weights from training-pixel frequencies (square-root inverse frequency, capped)
fg = data["train"][1].mean()
CLASS_WEIGHTS = [1.0, float(min(np.sqrt((1 - fg) / fg), 10.0))] if USE_CLASS_WEIGHTS else [1.0, 1.0]
print(f"nerve pixel fraction {fg:.4f} -> class weights {CLASS_WEIGHTS}")


def to_model_input(x):
    """Grayscale [0,255] -> 3-channel ImageNet (caffe) preprocessing used by ResNet50."""
    return preprocess_input(tf.repeat(x, 3, axis=-1))


def augment(x, y):
    """Flips plus mild intensity changes (the repo augments patches in 04_augment_data.py)."""
    xy = tf.concat([x, y], -1)
    if PATCH_TRAINING:
        xy = tf.image.random_crop(xy, (PATCH, PATCH, 2))
    xy = tf.image.random_flip_left_right(xy)
    x, y = xy[..., :1], xy[..., 1:]
    x = x * tf.random.uniform((), 0.85, 1.15) + tf.random.uniform((), -15.0, 15.0)
    return tf.clip_by_value(x, 0.0, 255.0), y


def make_ds(X, Y, training):
    ds = tf.data.Dataset.from_tensor_slices((X[..., None], Y[..., None]))
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), tf.cast(y, tf.float32)),
                num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(2048, seed=SEED).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (to_model_input(x),
                              tf.one_hot(tf.cast(y[..., 0], tf.int32), NUM_CLASSES)),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_ds = make_ds(*data["train"], training=True)
val_ds = make_ds(*data["val"], training=False)

# %% [markdown]
# ## 2. Model: ResNet50-U-Net (`ResNet_UNet` / `ResNet_UNet_BN` in `seg_models.py`)
# Encoder: headless ImageNet ResNet50 with `input_shape=(None, None, 3)`, so it is fully
# convolutional (train on patches, infer on whole images). Decoder: per stage, 2x upsampling,
# a 2x2 conv, concatenation with the skip, then two 3x3 convs. The repo's old-Keras skip
# names map to tf.keras names: `activation_40` = `conv4_block6_out` (1/16),
# `activation_22` = `conv3_block4_out` (1/8), `activation_1` = `conv1_relu` (1/2).
# `conv2_block3_out` (1/4) is added so every resolution has a skip. A final upsampling stage
# without a skip returns to full resolution. The output is a linear `logits` layer followed by
# softmax, which keeps the logits available for temperature scaling.

# %%
def decoder_stage(x, skip, f, bn):
    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2D(f, 2, padding="same", activation="relu")(x)
    if skip is not None:
        x = layers.Concatenate()([x, skip])
    for _ in range(2):
        x = layers.Conv2D(f, 3, padding="same", use_bias=not bn)(x)
        if bn:
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return x


def build_resnet_unet(num_classes=NUM_CLASSES, decoder=DECODER):
    inp = keras.Input((None, None, 3))
    enc = ResNet50(include_top=False, weights="imagenet", input_tensor=inp)
    skip_names = ["conv4_block6_out", "conv3_block4_out", "conv2_block3_out", "conv1_relu", None]
    widths = [32] * 5 if decoder == "base" else [512, 256, 128, 64, 32]
    x = enc.get_layer("conv5_block3_out").output
    for name, f in zip(skip_names, widths):
        x = decoder_stage(x, enc.get_layer(name).output if name else None, f, bn=(decoder == "bn"))
    logits = layers.Conv2D(num_classes, 1, name="logits", dtype="float32")(x)
    probs = layers.Softmax(name="probs", dtype="float32")(logits)
    return keras.Model(inp, probs, name="resnet50_unet"), enc


model, encoder = build_resnet_unet()
print(f"{model.count_params() / 1e6:.1f} M parameters")

# %% [markdown]
# ## 3. Loss and metrics
# Weighted categorical cross-entropy: each pixel's loss is multiplied by its class weight,
# which is what the repo's per-pixel `sample_weight_mode="temporal"` does. Training also
# tracks pixel accuracy, weighted (class-balanced) accuracy, and nerve Dice.

# %%
CW = tf.constant(CLASS_WEIGHTS, tf.float32)


def weighted_cce(y_true, y_pred):
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    ce = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
    w = tf.reduce_sum(y_true * CW, axis=-1)
    return tf.reduce_sum(w * ce) / tf.reduce_sum(w)


def weighted_accuracy(y_true, y_pred):
    """Mean per-class recall over the classes present in the batch."""
    t, p = tf.argmax(y_true, -1), tf.argmax(y_pred, -1)
    num, den = 0.0, 0.0
    for c in range(NUM_CLASSES):
        m = tf.cast(tf.equal(t, c), tf.float32)
        n = tf.reduce_sum(m)
        rec = tf.reduce_sum(m * tf.cast(tf.equal(p, c), tf.float32)) / tf.maximum(n, 1.0)
        present = tf.cast(n > 0, tf.float32)
        num += rec * present; den += present
    return num / tf.maximum(den, 1.0)


def nerve_dice(y_true, y_pred):
    t = y_true[..., 1]
    p = tf.cast(y_pred[..., 1] > 0.5, tf.float32)
    return (2.0 * tf.reduce_sum(t * p) + 1.0) / (tf.reduce_sum(t) + tf.reduce_sum(p) + 1.0)


METRICS = ["accuracy", weighted_accuracy, nerve_dice]

# %% [markdown]
# ## 4. Training: stage 1 (frozen encoder), then stage 2 (fine-tune everything)

# %%
ckpt_path = os.path.join(OUT_DIR, "resnet_unet_best.weights.h5")


def callbacks(tag):
    return [keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_nerve_dice", mode="max",
                                            save_best_only=True, save_weights_only=True),
            keras.callbacks.EarlyStopping(monitor="val_nerve_dice", mode="max", patience=8,
                                          restore_best_weights=True),
            keras.callbacks.CSVLogger(os.path.join(OUT_DIR, f"resnet_unet_{tag}.csv"))]


encoder.trainable = False
model.compile(keras.optimizers.Adam(STAGE1_LR), loss=weighted_cce, metrics=METRICS)
h1 = model.fit(train_ds, validation_data=val_ds, epochs=STAGE1_EPOCHS, callbacks=callbacks("stage1"))

encoder.trainable = True
model.compile(keras.optimizers.Adam(STAGE2_LR), loss=weighted_cce, metrics=METRICS)
h2 = model.fit(train_ds, validation_data=val_ds, epochs=STAGE2_EPOCHS, callbacks=callbacks("stage2"))
model.load_weights(ckpt_path)

hist = pd.concat([pd.DataFrame(h1.history), pd.DataFrame(h2.history)], ignore_index=True)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
hist[["loss", "val_loss"]].plot(ax=ax[0], title="weighted CE")
hist[["weighted_accuracy", "val_weighted_accuracy"]].plot(ax=ax[1], title="weighted accuracy")
hist[["nerve_dice", "val_nerve_dice"]].plot(ax=ax[2], title="nerve Dice")
for a in ax: a.axvline(STAGE1_EPOCHS - 0.5, color="gray", ls="--")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Logits on validation and test (full images, fully convolutional)
# For two classes, softmax(l / T)[nerve] = sigmoid((l1 - l0) / T), so only the logit
# difference `z` is stored.

# %%
logit_model = keras.Model(model.input, model.get_layer("logits").output)


def predict_z(X, bs=32):
    out = np.zeros(X.shape, np.float16)
    for k in range(0, len(X), bs):
        xb = to_model_input(tf.constant(X[k:k + bs, ..., None], tf.float32))
        l = logit_model.predict(xb, verbose=0)
        out[k:k + bs] = (l[..., 1] - l[..., 0]).astype(np.float16)
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


z_val, z_test = predict_z(data["val"][0]), predict_z(data["test"][0])
y_val, y_test = data["val"][1], data["test"][1]

# %% [markdown]
# ## 6. Temperature scaling (calibration)
# Fit T on validation pixels by minimising the NLL, then compare NLL and expected calibration
# error (ECE, 15 bins) before and after on the test subjects.

# %%
rng = np.random.default_rng(SEED)


def sample_pixels(z, y, n=2_000_000):
    idx = rng.integers(0, z.size, n)
    return z.ravel()[idx].astype(np.float64), y.ravel()[idx].astype(np.float64)


def nll(z, y, T):
    s = z / T
    return np.mean(np.logaddexp(0.0, s) - y * s)


def ece(p, y, n_bins=15):
    conf = np.maximum(p, 1 - p)
    correct = ((p > 0.5) == (y > 0.5)).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    e, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
            rows.append((conf[m].mean(), correct[m].mean()))
    return e, np.array(rows)


zv, yv = sample_pixels(z_val, y_val)
res = minimize_scalar(lambda T: nll(zv, yv, T), bounds=(0.05, 20.0), method="bounded")
T = float(res.x)
print(f"fitted temperature T = {T:.3f}")

zt, yt = sample_pixels(z_test, y_test)
calib = {}
for name, t in [("uncalibrated (T=1)", 1.0), (f"temperature scaled (T={T:.2f})", T)]:
    e, rel = ece(sigmoid(zt / t), yt)
    calib[name] = dict(NLL=nll(zt, yt, t), ECE=e)
    plt.plot(rel[:, 0], rel[:, 1], "o-", label=name)
plt.plot([0.5, 1], [0.5, 1], "k--", lw=1)
plt.xlabel("confidence"); plt.ylabel("accuracy"); plt.title("Reliability diagram (test pixels)")
plt.legend(); plt.show()
print(pd.DataFrame(calib).T.round(5))

p_val, p_test = sigmoid(z_val.astype(np.float32) / T), sigmoid(z_test.astype(np.float32) / T)

# %% [markdown]
# ## 7. Confidence maps
# Confidence is max(p, 1 - p) after temperature scaling, and entropy is shown as well. Low
# confidence, usually along nerve borders and on ambiguous images, marks where a clinician
# should look.

# %%
pos_ids = np.where(y_test.reshape(len(y_test), -1).any(1))[0][:4]
fig, axes = plt.subplots(len(pos_ids), 4, figsize=(13, 2.6 * len(pos_ids)))
for r, i in enumerate(pos_ids):
    p = p_test[i]
    ent = -(p * np.log(p + 1e-8) + (1 - p) * np.log(1 - p + 1e-8))
    for c, (im, t, cm) in enumerate([(data["test"][0][i], "image + GT", "gray"),
                                     (p, "P(nerve)", "magma"),
                                     (np.maximum(p, 1 - p), "confidence", "viridis"),
                                     (ent, "entropy", "inferno")]):
        axes[r, c].imshow(im, cmap=cm)
        if c == 0:
            axes[r, c].contour(y_test[i], colors="lime", linewidths=1)
        axes[r, c].set_title(t, fontsize=9); axes[r, c].axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 8. Repo-style pixel evaluation (as in `06_model_evaluation.py`)
# Pixel accuracy, weighted accuracy, confusion matrix, per-class recall, and per-class ROC/AUC
# at model resolution on the test subjects.

# %%
pred_pix = (p_test > 0.5).ravel()
true_pix = y_test.ravel().astype(bool)
cm = confusion_matrix(true_pix, pred_pix, labels=[False, True])
recall_per_class = cm.diagonal() / cm.sum(1)
print(f"pixel accuracy      {cm.diagonal().sum() / cm.sum():.4f}")
print(f"weighted accuracy   {recall_per_class.mean():.4f}")
print(f"per-class recall    background {recall_per_class[0]:.4f} | nerve {recall_per_class[1]:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(cm / cm.sum(1, keepdims=True), display_labels=["background", "nerve"]
                       ).plot(ax=ax[0], values_format=".3f", colorbar=False)
ax[0].set_title("Pixel confusion matrix (row-normalised)")
idx = rng.integers(0, p_test.size, 2_000_000)
for cls, (yy, ss) in {"nerve": (true_pix[idx], p_test.ravel()[idx]),
                      "background": (~true_pix[idx], 1 - p_test.ravel()[idx])}.items():
    fpr, tpr, _ = roc_curve(yy, ss)
    ax[1].plot(fpr, tpr, label=f"{cls} AUC = {roc_auc_score(yy, ss):.4f}")
ax[1].plot([0, 1], [0, 1], "k--", lw=1); ax[1].set_title("Per-class pixel ROC"); ax[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 9. Common evaluation (shared with Methods 1 and 3) and whole-image classification

# %%
val_gts = load_full_res_masks(splits["val"]["mask"])
test_gts = load_full_res_masks(splits["test"]["mask"])
THR, MIN_AREA, grid = tune_postprocessing(p_val, val_gts)
print(f"chosen threshold={THR}, min_area={MIN_AREA}")
print(grid.round(4))

metrics, per_image = evaluate_segmentation(p_test, test_gts, THR, MIN_AREA)
metrics.update({"temperature": T, "test_pixel_ECE_after_TS": calib[list(calib)[1]]["ECE"],
                "test_pixel_ECE_before_TS": calib[list(calib)[0]]["ECE"]})
print_metrics(metrics, "ResNet50-U-Net test set (tuned post-processing)")
pd.Series(metrics).to_csv(os.path.join(OUT_DIR, "resnet_unet_test_metrics.csv"))

# Whole-image classification: nerve present vs absent, derived from the segmentation
cm_img = confusion_matrix(per_image.gt_present, per_image.pred_present, labels=[False, True])
ConfusionMatrixDisplay(cm_img, display_labels=["no nerve", "nerve"]).plot(colorbar=False)
plt.title("Image-level classification from segmentation"); plt.show()

test_imgs = [read_gray(p) for p in splits["test"].image]
show_examples(test_imgs, test_gts, p_test, THR, MIN_AREA, title="ResNet50-U-Net")

# %% [markdown]
# ## 10. Kaggle submission (optional)

# %%
if MAKE_SUBMISSION and os.path.isdir(TEST_DIR):
    test_files = sorted(glob.glob(os.path.join(TEST_DIR, "*.tif")),
                        key=lambda p: int(os.path.basename(p)[:-4]))
    rows = []
    for k in range(0, len(test_files), 256):
        chunk = test_files[k:k + 256]
        X, _ = load_resized(chunk)
        probs = sigmoid(predict_z(X).astype(np.float32) / T)
        for p, prob in zip(chunk, probs):
            mask = postprocess(to_full_res(prob) > THR, MIN_AREA)
            rows.append((int(os.path.basename(p)[:-4]), rle_encode(mask)))
    sub = pd.DataFrame(rows, columns=["img", "pixels"]).sort_values("img")
    sub.to_csv(os.path.join(OUT_DIR, "submission_resnet_unet.csv"), index=False)
    print("submission written:", len(sub), "rows")
