# %% [markdown]
# # Method 1: Selective Kernel U-Net (SK-U-Net) for ultrasound nerve segmentation
#
# **Paper:** Byra M., Jarosik P., Szubert A., et al. *Breast mass segmentation in ultrasound
# with selective kernel U-Net convolutional neural network.* Biomedical Signal Processing and
# Control 61 (2020) 102027. https://www.sciencedirect.com/science/article/pii/S174680942030183X
# **Code:** https://github.com/mbyr/bus_seg
#
# **What the method does.** Every convolution block of a U-Net is replaced by a *selective
# kernel (SK) block*. The block has two parallel 3x3 convolution branches, one dilated
# (rate 2) and one regular. Their sum is pooled globally and passed through a two-layer
# bottleneck (compression 0.5) to a sigmoid attention vector `a`. The output is
# `a * dilated + (1 - a) * regular`. The network therefore learns, per feature map and per
# image, how large a receptive field to use. That suits nerves in ultrasound, which vary a
# lot in size and appearance.
#
# **Training recipe from the paper, kept here:** 224 x 224 input (bicubic for images,
# nearest-neighbour for masks), 3x3 median filter, horizontal flips plus Gaussian
# noise/blur augmentation, loss = 1 - Dice, Adam (lr 1e-3, beta1 0.9), learning rate x0.9
# after 4 epochs without validation improvement, early stopping after 11, batch size 12.
#
# **Adapted for this dataset:** a binary nerve mask (BP nerve), patient-wise split, the
# Kaggle Dice convention for empty masks, and post-processing tuned on validation.
#
# **Measures reported** (the first four follow the paper): mean Dice, mean Dice for cases
# with Dice > 0.5, pixel accuracy, pixel AUC, detection rate (centroid of the predicted ROI
# inside the manual ROI), plus Kaggle mean Dice, IoU, VOE (from the repo's `voe_coef_np`),
# precision, recall, specificity, and image-level nerve-presence accuracy, F1 and AUC.
# The notebook also repeats the paper's analysis of how much the SK blocks rely on the
# dilated branch as structure size changes (Spearman correlation).

# %% [markdown]
# ## 0. Setup
# Place this file in the ultrasound-nerve-segmentation folder (next to train/ and test/) and
# start Jupyter from that folder. Requirements:
# `pip install tensorflow opencv-python scikit-learn pandas matplotlib scipy`.
# Tested against the Keras 3 / TensorFlow 2.16+ API.

# %%
import os, glob, random, time
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

import tensorflow as tf
import keras
from keras import layers

# %%
# ---------------- configuration ----------------
DATA_DIR = "."   # the notebook sits in ultrasound-nerve-segmentation/, next to train/ and test/
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
OUT_DIR = "./outputs_m1"   # checkpoints, metrics and submissions are saved here
os.makedirs(OUT_DIR, exist_ok=True)
assert os.path.isdir(TRAIN_DIR), (
    f"train/ not found in {os.path.abspath(DATA_DIR)}. Start Jupyter from the "
    "ultrasound-nerve-segmentation folder, or set DATA_DIR to that folder.")

SEED = 42
IMG_SIZE = 224             # paper: 224 x 224
BATCH_SIZE = 12            # paper: 12
LR = 1e-3                  # paper: Adam, lr 0.001, beta1 0.9
LR_DECAY, LR_PATIENCE = 0.9, 4   # paper: lr x0.9 after 4 epochs without improvement
EARLY_STOP_PATIENCE = 11   # paper: stop after 11 epochs without improvement
MAX_EPOCHS = 100
MODEL_TYPE = "sk_unet"     # "sk_unet" (the method) or "unet" (the paper's baseline)
BASE_FILTERS = 32          # 32-64-128-256 encoder, 512 bottleneck
ATTENTION_GATES = False    # optional flag from the repo (attention gates on skips)
HALF_NET = False           # repo flag: SK blocks in the encoder only
MAKE_SUBMISSION = True     # write a Kaggle submission for the 5,508 test images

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
# ## 1. Data: index, split, preprocessing (median filter + resize)

# %%
df = patient_split(index_dataset(TRAIN_DIR), seed=SEED)
print(df.groupby("split").agg(images=("image", "size"), subjects=("subject", "nunique"),
                              frac_with_nerve=("has_nerve", "mean")))


def load_preprocessed(paths, masks=None):
    """Paper preprocessing: 3x3 median filter, bicubic resize; masks use nearest neighbour."""
    X = np.zeros((len(paths), IMG_SIZE, IMG_SIZE), np.uint8)
    Y = None if masks is None else np.zeros_like(X)
    for i, p in enumerate(paths):
        img = cv2.medianBlur(read_gray(p), 3)
        X[i] = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
        if masks is not None:
            m = (read_gray(masks[i]) > 0).astype(np.uint8)
            Y[i] = cv2.resize(m, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    return X, Y


t0 = time.time()
splits = {s: df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"]}
data = {s: load_preprocessed(d.image.tolist(), d["mask"].tolist()) for s, d in splits.items()}
print(f"loaded in {time.time() - t0:.0f}s:", {s: v[0].shape for s, v in data.items()})

# %%
GAUSS_K = tf.constant(cv2.getGaussianKernel(5, 1.0) @ cv2.getGaussianKernel(5, 1.0).T,
                      tf.float32)[:, :, None, None]


def augment(x, y):
    """Paper augmentation: horizontal flip, Gaussian noise, Gaussian blur."""
    if tf.random.uniform(()) < 0.5:
        x, y = tf.image.flip_left_right(x), tf.image.flip_left_right(y)
    if tf.random.uniform(()) < 0.3:
        x = tf.nn.depthwise_conv2d(x[None], GAUSS_K, [1, 1, 1, 1], "SAME")[0]
    if tf.random.uniform(()) < 0.3:
        x = x + tf.random.normal(tf.shape(x), stddev=tf.random.uniform((), 0.0, 0.05))
    return tf.clip_by_value(x, 0.0, 1.0), y


def make_ds(X, Y, training):
    ds = tf.data.Dataset.from_tensor_slices((X[..., None], Y[..., None]))
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, tf.cast(y, tf.float32)),
                num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(2048, seed=SEED).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_ds = make_ds(*data["train"], training=True)
val_ds = make_ds(*data["val"], training=False)

# %% [markdown]
# ## 2. Model: SK-U-Net
# `sk_layer` follows `selective_layer` in the repo's `seg_lib.py`: a dilated (rate 2) and a
# regular 3x3 conv (each with BN and ReLU), summed, global average pooling, Dense(C x 0.5,
# ReLU), Dense(C, sigmoid) gives the attention `a`, and the output is
# `a * dilated + (1 - a) * regular`. Each U-Net level stacks two SK layers in place of the
# usual two convolutions. Upsampling uses transposed convolutions.


# %%
class SKFuse(layers.Layer):
    """out = a * dilated + (1 - a) * regular, with a of shape (B, C) broadcast over H, W."""
    def call(self, inputs):
        d, c, a = inputs
        a = a[:, None, None, :]
        return d * a + c * (1.0 - a)


class ScaleByMap(layers.Layer):
    """Multiply a feature map (B,H,W,C) by a spatial gate (B,H,W,1)."""
    def call(self, inputs):
        x, g = inputs
        return x * g


def conv_bn_relu(x, f, dilation=1, name=None):
    x = layers.Conv2D(f, 3, padding="same", dilation_rate=dilation, use_bias=False,
                      kernel_initializer="he_normal", name=name)(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def sk_layer(x, filters, compression=0.5, dropout=0.0, name="sk"):
    d = conv_bn_relu(x, filters, dilation=2, name=f"{name}_dilated")
    c = conv_bn_relu(x, filters, dilation=1, name=f"{name}_regular")
    s = layers.Add()([d, c])
    z = layers.GlobalAveragePooling2D()(s)
    z = layers.Dense(max(1, int(filters * compression)), activation="relu", name=f"{name}_fc")(z)
    a = layers.Dense(filters, activation="sigmoid", name=f"{name}_att")(z)
    out = SKFuse(name=f"{name}_fuse")([d, c, a])
    if dropout > 0:
        out = layers.SpatialDropout2D(dropout)(out)
    return out


def block(x, f, name, use_sk):
    if use_sk:
        x = sk_layer(x, f, name=f"{name}a")
        return sk_layer(x, f, name=f"{name}b")
    x = conv_bn_relu(x, f)
    return conv_bn_relu(x, f)


def attention_gate(skip, gating, inter):
    """Additive attention gate (Oktay et al.); optional flag in the bus_seg repo."""
    th = layers.Conv2D(inter, 1)(skip)
    ph = layers.Conv2D(inter, 1)(gating)
    psi = layers.Conv2D(1, 1, activation="sigmoid")(layers.Activation("relu")(layers.Add()([th, ph])))
    return ScaleByMap()([skip, psi])


def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 1), base=BASE_FILTERS, depth=4,
               use_sk=True, half_net=False, attention_gates=False):
    inp = keras.Input(input_shape)
    x, skips = inp, []
    for i in range(depth):
        x = block(x, base * 2 ** i, f"enc{i}", use_sk)
        skips.append(x)
        x = layers.MaxPooling2D()(x)
    x = block(x, base * 2 ** depth, "bott", use_sk)
    for i in reversed(range(depth)):
        f = base * 2 ** i
        x = layers.Conv2DTranspose(f, 2, strides=2, padding="same")(x)
        s = attention_gate(skips[i], x, max(1, f // 2)) if attention_gates else skips[i]
        x = layers.Concatenate()([x, s])
        x = block(x, f, f"dec{i}", use_sk and not half_net)
    out = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32", name="mask")(x)
    return keras.Model(inp, out, name=MODEL_TYPE)


model = build_unet(use_sk=(MODEL_TYPE == "sk_unet"), half_net=HALF_NET,
                   attention_gates=ATTENTION_GATES)
print(f"{model.name}: {model.count_params() / 1e6:.2f} M parameters")

# %% [markdown]
# ## 3. Loss and training (paper settings)

# %%
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.cast(y_true, tf.float32)
    inter = tf.reduce_sum(y_true * y_pred)
    return (2.0 * inter + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)


def dice_loss(y_true, y_pred):
    """Paper cost function: J = 1 - Dice."""
    return 1.0 - dice_coef(y_true, y_pred)


model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR, beta_1=0.9),
              loss=dice_loss, metrics=[dice_coef, "binary_accuracy"])

ckpt_path = os.path.join(OUT_DIR, f"{MODEL_TYPE}_best.weights.h5")
callbacks = [
    keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_dice_coef", mode="max",
                                    save_best_only=True, save_weights_only=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_dice_coef", mode="max",
                                      factor=LR_DECAY, patience=LR_PATIENCE, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_dice_coef", mode="max",
                                  patience=EARLY_STOP_PATIENCE, restore_best_weights=True),
    keras.callbacks.CSVLogger(os.path.join(OUT_DIR, f"{MODEL_TYPE}_log.csv")),
]
history = model.fit(train_ds, validation_data=val_ds, epochs=MAX_EPOCHS, callbacks=callbacks)
model.load_weights(ckpt_path)

# %%
h = pd.DataFrame(history.history)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
h[["loss", "val_loss"]].plot(ax=ax[0], title="Dice loss")
h[["dice_coef", "val_dice_coef"]].plot(ax=ax[1], title="Dice (batch-wise, soft)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Tune post-processing on validation, then evaluate on the held-out test subjects

# %%
def predict_probs(X):
    return model.predict(X[..., None].astype(np.float32) / 255.0, batch_size=32, verbose=0)[..., 0]


val_probs, test_probs = predict_probs(data["val"][0]), predict_probs(data["test"][0])
val_gts = load_full_res_masks(splits["val"]["mask"])
test_gts = load_full_res_masks(splits["test"]["mask"])

THR, MIN_AREA, grid = tune_postprocessing(val_probs, val_gts)
print(f"chosen threshold={THR}, min_area={MIN_AREA}")
display(grid.round(4)) if "display" in globals() else print(grid.round(4))

raw_metrics, _ = evaluate_segmentation(test_probs, test_gts, thr=0.5, min_area=0, keep_largest=False)
metrics, per_image = evaluate_segmentation(test_probs, test_gts, THR, MIN_AREA)
print_metrics(raw_metrics, f"{MODEL_TYPE} test set, raw (thr 0.5, no post-processing)")
print_metrics(metrics, f"{MODEL_TYPE} test set, tuned post-processing")
pd.Series(metrics).to_csv(os.path.join(OUT_DIR, f"{MODEL_TYPE}_test_metrics.csv"))

# %%
test_imgs = [read_gray(p) for p in splits["test"].image]
show_examples(test_imgs, test_gts, test_probs, THR, MIN_AREA, title=MODEL_TYPE)

# %% [markdown]
# ## 5. Paper analysis: does the network use dilated kernels more for larger structures?
# Byra et al. report a Spearman correlation of about 0.7 between mass size and use of the
# dilated branch in the expansion path. Here the mean attention coefficient `a` (near 1 means
# dilated is favoured) is computed per image for the encoder and the decoder SK layers, and
# correlated with the nerve area on positive test images.

# %%
if MODEL_TYPE == "sk_unet":
    att_layers = [l for l in model.layers if l.name.endswith("_att")]
    att_model = keras.Model(model.input, [l.output for l in att_layers])
    pos = np.array([g.any() for g in test_gts])
    Xp = data["test"][0][pos][..., None].astype(np.float32) / 255.0
    atts = att_model.predict(Xp, batch_size=32, verbose=0)
    enc = np.mean([a.mean(1) for l, a in zip(att_layers, atts) if l.name.startswith("enc")], 0)
    dec = np.mean([a.mean(1) for l, a in zip(att_layers, atts) if l.name.startswith("dec")], 0)
    area = np.array([g.sum() for g, is_pos in zip(test_gts, pos) if is_pos])
    for nm, v in [("encoder", enc), ("decoder", dec)]:
        r, p = spearmanr(area, v)
        print(f"{nm}: mean attention to dilated branch {v.mean():.3f}, "
              f"Spearman rho vs nerve area = {r:.3f} (p = {p:.3g})")
    plt.figure(figsize=(5, 3.5))
    plt.scatter(area, dec, s=8, alpha=.6, label="decoder"); plt.scatter(area, enc, s=8, alpha=.6, label="encoder")
    plt.xlabel("nerve area (pixels, 420x580)"); plt.ylabel("mean SK attention (dilated)")
    plt.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Kaggle submission (optional)
# The competition is closed, but late submissions are still scored on the public and
# private leaderboards.

# %%
if MAKE_SUBMISSION and os.path.isdir(TEST_DIR):
    test_files = sorted(glob.glob(os.path.join(TEST_DIR, "*.tif")),
                        key=lambda p: int(os.path.basename(p)[:-4]))
    rows = []
    for k in range(0, len(test_files), 256):
        chunk = test_files[k:k + 256]
        X, _ = load_preprocessed(chunk)
        for p, prob in zip(chunk, predict_probs(X)):
            mask = postprocess(to_full_res(prob) > THR, MIN_AREA)
            rows.append((int(os.path.basename(p)[:-4]), rle_encode(mask)))
    sub = pd.DataFrame(rows, columns=["img", "pixels"]).sort_values("img")
    sub.to_csv(os.path.join(OUT_DIR, f"submission_{MODEL_TYPE}.csv"), index=False)
    print("submission written:", len(sub), "rows")
