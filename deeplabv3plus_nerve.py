# -*- coding: utf-8 -*-
"""
DeepLabV3+ for the Kaggle "Ultrasound Nerve Segmentation" competition
https://www.kaggle.com/competitions/ultrasound-nerve-segmentation

Adapted from the keras-io DeepLabV3+ example (Soumik Rakshit). Main changes vs. the
CIHP example and why:

  Data
  - 420x580 grayscale .tif images + binary masks (<subject>_<n>.tif / <subject>_<n>_mask.tif),
    loaded with OpenCV (tf.image can't decode TIFF) and cached in memory as uint8.
  - Non-square input 256x352 (keeps the 420:580 aspect ratio, divisible by 16).
  - Train/val split BY SUBJECT (GroupShuffleSplit) so near-identical frames of the same
    patient don't leak into validation and inflate the score.
  - Optional removal of "contradictory" near-duplicate frames (same image, one annotated,
    one not), a known label-noise issue in this dataset.
  - Augmentation applied jointly to image + mask (flip, small rotation/zoom/shift) plus
    per-sample brightness/contrast on the image only.

  Model
  - Grayscale input repeated to 3 channels so ImageNet ResNet50 weights are usable.
  - ASPP dilation rates scaled to the 16x22 feature map (3, 6, 9 instead of 6, 12, 18,
    which mostly sample zero padding on a map this small); separable atrous convs in ASPP
    and decoder (as in the DeepLabV3+ paper) -> fewer params/FLOPs; dropout after ASPP.
  - Single-channel sigmoid output (binary task) instead of a 20-class softmax.

  Training
  - Loss = BCE + per-image soft Dice (the competition metric is mean per-image Dice).
  - Metric = competition Dice (empty prediction on empty mask scores 1). Pixel accuracy
    is dropped: ~99% of pixels are background, so it is meaningless here.
  - Two stages: warm up the head with the backbone frozen, then fine-tune everything
    with AdamW + cosine decay with warmup. Backbone BatchNorm stays frozen.
  - Mixed precision on GPU, checkpoint on best val Dice, early stopping.

  Inference
  - Horizontal-flip test-time augmentation.
  - Post-processing tuned on validation: probability threshold, keep-largest-blob, and
    minimum-area filter (~half the images contain no nerve, so suppressing small false
    positives is one of the biggest levers on this metric).
  - Probabilities upsampled to 420x580, then RLE-encoded (column-major, 1-indexed)
    into submission.csv.

Requirements: tensorflow (Keras 3), opencv-python, scikit-learn, matplotlib, kaggle.
"""

import os
import zipfile
import subprocess
from glob import glob

import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers, ops
from sklearn.model_selection import GroupShuffleSplit

# ----------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------
def _find_data_dir():
    """Use $NERVE_DATA_DIR if set; otherwise look for a folder containing train/
    next to this script, in the working directory, or in ./ultrasound-nerve-segmentation."""
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    candidates = [
        os.environ.get("NERVE_DATA_DIR", ""),
        script_dir,
        os.path.join(script_dir, "ultrasound-nerve-segmentation"),
        os.getcwd(),
        os.path.join(os.getcwd(), "ultrasound-nerve-segmentation"),
    ]
    for c in candidates:
        if c and os.path.isdir(os.path.join(c, "train")):
            return c
    return os.path.join(script_dir, "ultrasound-nerve-segmentation")  # download target


DATA_DIR = _find_data_dir()
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

ORIG_H, ORIG_W = 420, 580          # native image size
IMG_H, IMG_W = 256, 352            # model input (same aspect ratio, divisible by 16)

BATCH_SIZE = 16
EPOCHS_WARMUP = 5                  # stage 1: backbone frozen
EPOCHS_FINETUNE = 40               # stage 2: full fine-tune (early stopping may end sooner)
LR_WARMUP = 1e-3
LR_FINETUNE = 3e-4
WEIGHT_DECAY = 1e-4
ASPP_RATES = (3, 6, 9)
VAL_FRACTION = 0.15
CLEAN_CONTRADICTIONS = False       # set True to drop unannotated near-duplicates
CONTRADICTION_SIM = 0.99           # cosine similarity threshold for "near-duplicate"
USE_MIXED_PRECISION = True
SEED = 42

WEIGHTS_PATH = "best_deeplabv3plus_nerve.weights.h5"
SUBMISSION_PATH = "submission.csv"

keras.utils.set_random_seed(SEED)
if USE_MIXED_PRECISION and tf.config.list_physical_devices("GPU"):
    keras.mixed_precision.set_global_policy("mixed_float16")
AUTOTUNE = tf.data.AUTOTUNE


# ----------------------------------------------------------------------------------
# Download (needs ~/.kaggle/kaggle.json and the competition rules accepted on Kaggle)
# ----------------------------------------------------------------------------------
def download_data():
    if os.path.isdir(TRAIN_DIR) and os.path.isdir(TEST_DIR):
        print(f"Using data in {DATA_DIR}")
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        subprocess.run(
            ["kaggle", "competitions", "download", "-c",
             "ultrasound-nerve-segmentation", "-p", DATA_DIR],
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise SystemExit(
            "\nCould not download the data with the Kaggle CLI.\n"
            "Either:\n"
            "  1. Authenticate: run `kaggle auth login` in a terminal (or save your token\n"
            "     to ~/.kaggle/access_token), and accept the competition rules at\n"
            "     https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/rules\n"
            "  2. Or download the zip from the competition's Data tab in your browser and\n"
            f"     unzip it so that train/ and test/ sit inside:\n     {DATA_DIR}\n"
            "     (or set the NERVE_DATA_DIR environment variable to that folder).\n"
        )
    # The archive contains nested zips (train.zip, test.zip, ...): unpack until none left.
    done = set()
    while True:
        pending = [z for z in glob(os.path.join(DATA_DIR, "*.zip")) if z not in done]
        if not pending:
            break
        for z in pending:
            with zipfile.ZipFile(z) as f:
                f.extractall(DATA_DIR)
            done.add(z)


download_data()


# ----------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------
def _train_key(path):
    subject, idx = os.path.basename(path)[:-4].split("_")[:2]
    return int(subject), int(idx)


def list_train_pairs(train_dir):
    images = [f for f in glob(os.path.join(train_dir, "*.tif"))
              if not f.endswith("_mask.tif")]
    images.sort(key=_train_key)
    masks = [f[:-4] + "_mask.tif" for f in images]
    subjects = np.array([_train_key(f)[0] for f in images])
    return images, masks, subjects


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Could not read {path}")
    return cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)


def load_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"Could not read {path}")
    m = cv2.resize(m, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8)


def find_contradictions(X, Y, subjects, sim_threshold=CONTRADICTION_SIM):
    """Indices of unannotated frames that are near-duplicates of an annotated frame
    from the same subject (contradictory labels)."""
    has_mask = Y.reshape(len(Y), -1).max(axis=1) > 0
    drop = set()
    for s in np.unique(subjects):
        idx = np.where(subjects == s)[0]
        small = np.stack([
            cv2.resize(X[i, ..., 0], (44, 32), interpolation=cv2.INTER_AREA) for i in idx
        ]).reshape(len(idx), -1).astype(np.float32)
        small -= small.mean(axis=1, keepdims=True)
        small /= np.linalg.norm(small, axis=1, keepdims=True) + 1e-8
        sim = small @ small.T
        for a, b in zip(*np.where(np.triu(sim > sim_threshold, k=1))):
            ia, ib = idx[a], idx[b]
            if has_mask[ia] != has_mask[ib]:
                drop.add(ia if not has_mask[ia] else ib)
    return np.array(sorted(drop), dtype=int)


train_image_files, train_mask_files, subjects = list_train_pairs(TRAIN_DIR)
print(f"Found {len(train_image_files)} training images from {len(np.unique(subjects))} subjects")

X = np.stack([load_image(f) for f in train_image_files])[..., None]   # (N, H, W, 1) uint8
Y = np.stack([load_mask(f) for f in train_mask_files])[..., None]     # (N, H, W, 1) {0,1}
print("Images with a nerve:", f"{(Y.reshape(len(Y), -1).max(1) > 0).mean():.1%}")

if CLEAN_CONTRADICTIONS:
    drop = find_contradictions(X, Y, subjects)
    print(f"Dropping {len(drop)} contradictory near-duplicate frames")
    keep = np.setdiff1d(np.arange(len(X)), drop)
    X, Y, subjects = X[keep], Y[keep], subjects[keep]

# Patient-wise split
splitter = GroupShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=SEED)
train_idx, val_idx = next(splitter.split(X, groups=subjects))
X_train, Y_train = X[train_idx], Y[train_idx]
X_val, Y_val = X[val_idx], Y[val_idx]
print(f"Train: {len(X_train)} images / Val: {len(X_val)} images (disjoint subjects)")


# ----------------------------------------------------------------------------------
# tf.data pipeline + augmentation
# ----------------------------------------------------------------------------------
geometric_aug = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.03, fill_mode="reflect"),        # about +-11 degrees
    layers.RandomZoom((-0.1, 0.1), fill_mode="reflect"),
    layers.RandomTranslation(0.06, 0.06, fill_mode="reflect"),
], name="geometric_aug")


def augment(images, masks):
    images = tf.cast(images, tf.float32)
    masks = tf.cast(masks, tf.float32)
    # Same geometric transform for image and mask: stack them as channels.
    both = geometric_aug(tf.concat([images, masks * 255.0], axis=-1), training=True)
    images, masks = both[..., :1], both[..., 1:]
    masks = tf.cast(masks > 127.5, tf.float32)

    # Per-sample photometric jitter (image only).
    b = tf.shape(images)[0]
    contrast = tf.random.uniform([b, 1, 1, 1], 0.8, 1.2)
    brightness = tf.random.uniform([b, 1, 1, 1], -20.0, 20.0)
    mean = tf.reduce_mean(images, axis=[1, 2, 3], keepdims=True)
    images = tf.clip_by_value((images - mean) * contrast + mean + brightness, 0.0, 255.0)
    return images, masks


def to_float(images, masks):
    return tf.cast(images, tf.float32), tf.cast(masks, tf.float32)


def make_dataset(images, masks, training):
    ds = tf.data.Dataset.from_tensor_slices((images, masks))
    if training:
        ds = ds.shuffle(2048, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE, drop_remainder=training)
    ds = ds.map(augment if training else to_float, num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


train_dataset = make_dataset(X_train, Y_train, training=True)
val_dataset = make_dataset(X_val, Y_val, training=False)


# ----------------------------------------------------------------------------------
# DeepLabV3+ model
# ----------------------------------------------------------------------------------
def convolution_block(x, num_filters=256, kernel_size=3, dilation_rate=1, separable=False):
    if separable and kernel_size > 1:
        x = layers.SeparableConv2D(
            num_filters, kernel_size, dilation_rate=dilation_rate,
            padding="same", use_bias=False,
        )(x)
    else:
        x = layers.Conv2D(
            num_filters, kernel_size, dilation_rate=dilation_rate,
            padding="same", use_bias=False, kernel_initializer="he_normal",
        )(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def AtrousSpatialPyramidPooling(x, rates=ASPP_RATES):
    h, w = x.shape[1], x.shape[2]
    # Image-level pooling branch
    pool = layers.GlobalAveragePooling2D(keepdims=True)(x)
    pool = convolution_block(pool, kernel_size=1)
    pool = layers.UpSampling2D(size=(h, w), interpolation="bilinear")(pool)

    branches = [pool, convolution_block(x, kernel_size=1)]
    branches += [convolution_block(x, kernel_size=3, dilation_rate=r, separable=True)
                 for r in rates]
    x = layers.Concatenate(axis=-1)(branches)
    x = convolution_block(x, kernel_size=1)
    return layers.Dropout(0.3)(x)


def DeeplabV3Plus(img_h, img_w):
    model_input = keras.Input(shape=(img_h, img_w, 1))
    x = layers.Concatenate(axis=-1)([model_input, model_input, model_input])  # gray -> RGB
    x = keras.applications.resnet50.preprocess_input(x)
    backbone = keras.applications.ResNet50(
        weights="imagenet", include_top=False, input_tensor=x
    )
    high_level = backbone.get_layer("conv4_block6_2_relu").output   # stride 16
    low_level = backbone.get_layer("conv2_block3_2_relu").output    # stride 4

    x = AtrousSpatialPyramidPooling(high_level)
    x = layers.UpSampling2D(
        size=(low_level.shape[1] // x.shape[1], low_level.shape[2] // x.shape[2]),
        interpolation="bilinear",
    )(x)
    low_level = convolution_block(low_level, num_filters=48, kernel_size=1)

    x = layers.Concatenate(axis=-1)([x, low_level])
    x = convolution_block(x, separable=True)
    x = convolution_block(x, separable=True)
    x = layers.UpSampling2D(
        size=(img_h // x.shape[1], img_w // x.shape[2]), interpolation="bilinear"
    )(x)
    # Keep the head in float32 for numerically stable sigmoid/loss under mixed precision.
    x = layers.Conv2D(1, kernel_size=1, padding="same", dtype="float32")(x)
    model_output = layers.Activation("sigmoid", dtype="float32")(x)
    return keras.Model(model_input, model_output, name="deeplabv3plus_nerve"), backbone


def set_backbone_trainable(backbone, trainable):
    for layer in backbone.layers:
        # BatchNorm stays frozen (inference mode) to keep ImageNet statistics stable.
        layer.trainable = trainable and not isinstance(layer, layers.BatchNormalization)


model, backbone = DeeplabV3Plus(IMG_H, IMG_W)
model.summary()


# ----------------------------------------------------------------------------------
# Loss and metrics
# ----------------------------------------------------------------------------------
def soft_dice(y_true, y_pred, smooth=1.0):
    y_true = ops.cast(y_true, "float32")
    y_pred = ops.cast(y_pred, "float32")
    inter = ops.sum(y_true * y_pred, axis=(1, 2, 3))
    denom = ops.sum(y_true, axis=(1, 2, 3)) + ops.sum(y_pred, axis=(1, 2, 3))
    return (2.0 * inter + smooth) / (denom + smooth)


def bce_dice_loss(y_true, y_pred):
    y_true = ops.cast(y_true, "float32")
    bce = ops.mean(keras.losses.binary_crossentropy(y_true, y_pred), axis=(1, 2))
    return bce + (1.0 - soft_dice(y_true, y_pred))


def competition_dice(y_true, y_pred):
    """Per-image hard Dice at threshold 0.5; empty-vs-empty counts as 1."""
    y_true = ops.cast(y_true, "float32")
    y_pred = ops.cast(y_pred > 0.5, "float32")
    inter = ops.sum(y_true * y_pred, axis=(1, 2, 3))
    denom = ops.sum(y_true, axis=(1, 2, 3)) + ops.sum(y_pred, axis=(1, 2, 3))
    return ops.where(denom == 0, 1.0, 2.0 * inter / ops.maximum(denom, 1.0))


# ----------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------
monitor = "val_competition_dice"
callbacks = [
    keras.callbacks.ModelCheckpoint(
        WEIGHTS_PATH, monitor=monitor, mode="max",
        save_best_only=True, save_weights_only=True,
    ),
    keras.callbacks.EarlyStopping(
        monitor=monitor, mode="max", patience=10, restore_best_weights=True
    ),
    keras.callbacks.CSVLogger("training_log.csv", append=True),
]

# Stage 1: train ASPP + decoder only
set_backbone_trainable(backbone, False)
model.compile(
    optimizer=keras.optimizers.Adam(LR_WARMUP),
    loss=bce_dice_loss,
    metrics=[competition_dice],
)
history_1 = model.fit(
    train_dataset, validation_data=val_dataset, epochs=EPOCHS_WARMUP, callbacks=callbacks
)

# Stage 2: fine-tune the whole network
set_backbone_trainable(backbone, True)
steps_per_epoch = len(X_train) // BATCH_SIZE
warmup_steps = steps_per_epoch  # 1 epoch of LR warmup
schedule = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=LR_FINETUNE / 10,
    decay_steps=steps_per_epoch * EPOCHS_FINETUNE - warmup_steps,
    alpha=0.01,
    warmup_target=LR_FINETUNE,
    warmup_steps=warmup_steps,
)
model.compile(
    optimizer=keras.optimizers.AdamW(schedule, weight_decay=WEIGHT_DECAY, clipnorm=1.0),
    loss=bce_dice_loss,
    metrics=[competition_dice],
)
history_2 = model.fit(
    train_dataset, validation_data=val_dataset, epochs=EPOCHS_FINETUNE, callbacks=callbacks
)
model.load_weights(WEIGHTS_PATH)

# Curves (both stages concatenated)
history = {k: history_1.history.get(k, []) + history_2.history.get(k, [])
           for k in history_2.history}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history["loss"], label="train")
axes[0].plot(history["val_loss"], label="val")
axes[0].set_title("BCE + Dice loss")
axes[1].plot(history["competition_dice"], label="train")
axes[1].plot(history["val_competition_dice"], label="val")
axes[1].set_title("Dice (competition metric)")
for ax in axes:
    ax.axvline(EPOCHS_WARMUP - 0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("epoch")
    ax.legend()
plt.tight_layout()
plt.show()


# ----------------------------------------------------------------------------------
# Inference helpers: TTA, post-processing, RLE
# ----------------------------------------------------------------------------------
def predict_tta(model, images, batch_size=32):
    """images: (N, H, W, 1) uint8 -> (N, H, W) probabilities, averaged with h-flip."""
    x = images.astype(np.float32)
    p = model.predict(x, batch_size=batch_size, verbose=0)
    p_flip = model.predict(np.ascontiguousarray(x[:, :, ::-1]),
                           batch_size=batch_size, verbose=0)[:, :, ::-1]
    return ((p + p_flip) / 2.0)[..., 0]


def postprocess(prob, threshold=0.5, min_area_frac=0.0, largest_only=False):
    """Binarize; optionally keep only the largest blob; drop masks smaller than
    min_area_frac of the image (resolution-independent)."""
    mask = (prob > threshold).astype(np.uint8)
    if largest_only and mask.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n > 2:
            k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = (labels == k).astype(np.uint8)
    if mask.sum() < min_area_frac * mask.size:
        mask[:] = 0
    return mask


def tune_postprocessing(probs, masks,
                        thresholds=np.arange(0.30, 0.751, 0.05),
                        area_fracs=(0.0, 0.002, 0.004, 0.006, 0.008, 0.010,
                                    0.012, 0.015, 0.020)):
    """Grid-search post-processing to maximise mean per-image Dice on validation."""
    gt = masks.reshape(len(masks), -1).astype(bool)
    gt_empty = ~gt.any(axis=1)
    best_score, best_params = -1.0, None
    for thr in thresholds:
        for largest in (False, True):
            dice, area = np.empty(len(probs)), np.empty(len(probs))
            for i, p in enumerate(probs):
                m = postprocess(p, thr, 0.0, largest).reshape(-1).astype(bool)
                s = m.sum() + gt[i].sum()
                dice[i] = 1.0 if s == 0 else 2.0 * (m & gt[i]).sum() / s
                area[i] = m.mean()
            for frac in area_fracs:
                zeroed = area < frac
                # A zeroed prediction scores 1 on empty ground truth, 0 otherwise.
                score = np.where(zeroed, gt_empty.astype(float), dice).mean()
                if score > best_score:
                    best_score = score
                    best_params = dict(threshold=float(round(thr, 2)),
                                       min_area_frac=float(frac),
                                       largest_only=largest)
    return best_score, best_params


def rle_encode(mask):
    """Kaggle RLE: 1-indexed, pixels numbered top-to-bottom then left-to-right."""
    pixels = np.concatenate([[0], mask.T.flatten(), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(r) for r in runs)


# ----------------------------------------------------------------------------------
# Validation: tune post-processing and visualise
# ----------------------------------------------------------------------------------
val_probs = predict_tta(model, X_val)
raw_score, _ = tune_postprocessing(val_probs, Y_val[..., 0],
                                   thresholds=[0.5], area_fracs=[0.0])
best_score, best_params = tune_postprocessing(val_probs, Y_val[..., 0])
print(f"Val Dice, threshold 0.5 + TTA, no post-processing: {raw_score:.4f}")
print(f"Val Dice with tuned post-processing:              {best_score:.4f}  {best_params}")


def plot_val_samples(n=4):
    rng = np.random.default_rng(SEED)
    has = np.where(Y_val.reshape(len(Y_val), -1).max(1) > 0)[0]
    picks = rng.choice(has, size=min(n, len(has)), replace=False)
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 3.2 * len(picks)))
    axes = np.atleast_2d(axes)
    for row, i in zip(axes, picks):
        pred = postprocess(val_probs[i], **best_params)
        row[0].imshow(X_val[i, ..., 0], cmap="gray")
        row[0].set_title("Image")
        row[1].imshow(X_val[i, ..., 0], cmap="gray")
        row[1].contour(Y_val[i, ..., 0], colors="lime", linewidths=1)
        row[1].set_title("Ground truth")
        row[2].imshow(X_val[i, ..., 0], cmap="gray")
        row[2].contour(pred, colors="red", linewidths=1)
        row[2].set_title("Prediction")
        for ax in row:
            ax.axis("off")
    plt.tight_layout()
    plt.show()


plot_val_samples()


# ----------------------------------------------------------------------------------
# Test set -> submission.csv
# ----------------------------------------------------------------------------------
test_files = sorted(glob(os.path.join(TEST_DIR, "*.tif")),
                    key=lambda f: int(os.path.basename(f)[:-4]))
print(f"Predicting {len(test_files)} test images")

rows = []
CHUNK = 512  # keep memory bounded
for start in range(0, len(test_files), CHUNK):
    chunk = test_files[start:start + CHUNK]
    images = np.stack([load_image(f) for f in chunk])[..., None]
    probs = predict_tta(model, images)
    for f, p in zip(chunk, probs):
        p_full = cv2.resize(p, (ORIG_W, ORIG_H), interpolation=cv2.INTER_LINEAR)
        mask = postprocess(p_full, **best_params)
        rows.append((int(os.path.basename(f)[:-4]), rle_encode(mask)))

rows.sort()
with open(SUBMISSION_PATH, "w") as fh:
    fh.write("img,pixels\n")
    for img_id, rle in rows:
        fh.write(f"{img_id},{rle}\n")
empty_share = np.mean([r == "" for _, r in rows])
print(f"Wrote {SUBMISSION_PATH} ({len(rows)} rows, {empty_share:.1%} empty masks)")
