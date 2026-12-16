"""
utils.py - helper functions shared by the notebook AND the Streamlit app.

Keeping them in ONE place guarantees that training and deployment use
exactly the same preprocessing (a very common source of bugs otherwise).

Contents
--------
1. Dataset helpers   : find the dataset, read YOLO labels, read class names
2. Preprocessing     : crop each swimmer out of the image, build features
3. Stability helpers : posture (horizontal / vertical) from the box shape
4. CNN wrapper       : a Keras CNN with a scikit-learn style .fit/.predict
5. Deployment        : save / load all models + predict on one crop
"""
import os
import re
import json
import numpy as np
import pandas as pd
import cv2
from skimage.feature import hog

IMG_SIZE = 64                                   # every swimmer crop is resized to 64x64
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


# ----------------------------------------------------------------------
# 1. DATASET HELPERS
# ----------------------------------------------------------------------
def find_dataset_root(start="."):
    """Walk through `start` and return the first folder that contains
    both an `images/` and a `labels/` sub-folder (YOLO layout)."""
    for root, dirs, _ in os.walk(start):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if "images" in dirs and "labels" in dirs:
            return root
    raise FileNotFoundError(
        f"Could not find a folder with 'images/' and 'labels/' inside '{start}'. "
        "Download + unzip the dataset first (see the notebook, Step 1)."
    )


def load_annotations(root):
    """Read every YOLO .txt label file and return ONE ROW PER SWIMMER (box).

    YOLO line format:  class_id  x_center  y_center  width  height   (all 0-1)
    Polygon lines (class_id x1 y1 x2 y2 ...) are also accepted and converted
    to a bounding box.
    """
    rows, image_counts = [], {}
    for split in ("train", "val", "test"):
        img_dir = os.path.join(root, "images", split)
        lbl_dir = os.path.join(root, "labels", split)
        if not os.path.isdir(img_dir):
            continue
        n_images = 0
        for img_name in sorted(os.listdir(img_dir)):
            if not img_name.lower().endswith(IMG_EXT):
                continue
            n_images += 1
            stem = os.path.splitext(img_name)[0]
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            if not os.path.exists(lbl_path):
                continue
            nums = re.findall(r"\d+", stem)
            frame = int(nums[-1]) if nums else -1        # frame number from the file name
            with open(lbl_path) as f:
                for line in f:
                    p = line.split()
                    if len(p) < 5:
                        continue
                    cls, vals = int(float(p[0])), list(map(float, p[1:]))
                    if len(vals) == 4:
                        xc, yc, w, h = vals
                    else:                                  # polygon -> bounding box
                        xs, ys = vals[0::2], vals[1::2]
                        xc, yc = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                        w, h = max(xs) - min(xs), max(ys) - min(ys)
                    rows.append(dict(split=split, image=img_name, path=os.path.join(img_dir, img_name),
                                     frame=frame, class_id=cls, xc=xc, yc=yc, w=w, h=h))
        image_counts[split] = n_images
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No labelled objects were found - check the dataset folder structure.")
    return df, image_counts


def load_class_names(root, class_ids):
    """Read class names from data.yaml (if the dataset has one).
    Otherwise fall back to generic names - EDIT them in the notebook if you know the real ones."""
    import yaml
    for folder in (root, os.path.dirname(os.path.abspath(root)), "."):
        for fname in ("data.yaml", "dataset.yaml", "classes.yaml"):
            path = os.path.join(folder, fname)
            if os.path.exists(path):
                with open(path) as f:
                    names = (yaml.safe_load(f) or {}).get("names")
                if isinstance(names, list):
                    return {i: str(n) for i, n in enumerate(names)}
                if isinstance(names, dict):
                    return {int(k): str(v) for k, v in names.items()}
    txt = os.path.join(root, "classes.txt")
    if os.path.exists(txt):
        with open(txt) as f:
            return {i: l.strip() for i, l in enumerate(f) if l.strip()}
    return {int(c): f"class_{c}" for c in class_ids}


# ----------------------------------------------------------------------
# 2. PREPROCESSING
# ----------------------------------------------------------------------
def crop_box(img_rgb, xc, yc, w, h, pad=0.15, size=IMG_SIZE):
    """Cut one swimmer out of the image (with a little padding) and resize it."""
    H, W = img_rgb.shape[:2]
    bw, bh = w * (1 + pad), h * (1 + pad)
    x1, x2 = int(max(0, (xc - bw / 2) * W)), int(min(W, (xc + bw / 2) * W))
    y1, y2 = int(max(0, (yc - bh / 2) * H)), int(min(H, (yc + bh / 2) * H))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return cv2.resize(img_rgb[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


def build_crops(df, max_per_class=None, seed=42):
    """Turn the annotation table into arrays of swimmer crops.

    Returns  X (N,64,64,3 uint8) , the matching rows of `df`.
    `max_per_class` limits samples per class to keep training fast.
    """
    if max_per_class:
        df = pd.concat([g.sample(min(len(g), max_per_class), random_state=seed)
                        for _, g in df.groupby("class_id")])
    crops, kept = [], []
    for path, group in df.groupby("path"):               # open every image only once
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for idx, r in group.iterrows():
            c = crop_box(img, r.xc, r.yc, r.w, r.h)
            if c is not None:
                crops.append(c)
                kept.append(idx)
    return np.array(crops, dtype=np.uint8), df.loc[kept]


def extract_features(crops):
    """Hand-crafted features for the classic ML models (SVM, Random Forest).

    * HOG   -> describes the SHAPE / outline of the body
    * HSV colour histogram -> describes colours (skin, swimsuit, bubbles ...)
    """
    feats = []
    for c in crops:
        gray = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)
        shape = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
        hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
        hist = np.concatenate([
            np.histogram(hsv[..., i], bins=8, range=(0, 180 if i == 0 else 256))[0] for i in range(3)
        ]).astype(np.float32)
        hist /= hist.sum() + 1e-9
        feats.append(np.concatenate([shape, hist]))
    return np.array(feats, dtype=np.float32)


# ----------------------------------------------------------------------
# 3. STABILITY HELPERS
# ----------------------------------------------------------------------
def posture_label(aspect_ratio):
    """Posture from box shape.  aspect_ratio = width / height.
    A swimmer stroking forward is usually wide (horizontal); an upright,
    barely-moving body is tall (vertical)."""
    if aspect_ratio >= 1.3:
        return "Horizontal"
    if aspect_ratio <= 0.77:
        return "Vertical"
    return "Diagonal / compact"


# ----------------------------------------------------------------------
# 4. CNN WRAPPER  (scikit-learn style API so it fits in the same for-loop)
# ----------------------------------------------------------------------
class KerasCNN:
    """CNN with 3 conv blocks (2 convs + BatchNorm + MaxPooling each) -> GlobalAveragePooling -> dense.

    Why it generalises better than a plain small CNN
    * stronger augmentation (flip, shift, zoom, brightness, contrast) -> robust to lighting changes
    * validation split by BLOCKS of neighbouring crops (not random frames), so early stopping
      sees genuinely "new" video clips and stops before over-fitting
    * learning-rate decay + weight decay + dropout
    NOTE: expects crops in frame order (build_crops already returns them sorted by file name).
    """

    def __init__(self, n_classes, img_size=IMG_SIZE, epochs=40, batch_size=32, seed=42):
        self.n_classes, self.img_size = n_classes, img_size
        self.epochs, self.batch_size, self.seed = epochs, batch_size, seed
        self.model, self.history = None, None

    @staticmethod
    def _block(L, filters):
        """conv -> BN -> conv -> BN -> MaxPooling -> light spatial dropout"""
        return [
            L.Conv2D(filters, 3, padding="same", activation="relu"), L.BatchNormalization(momentum=0.9),
            L.Conv2D(filters, 3, padding="same", activation="relu"), L.BatchNormalization(momentum=0.9),
            L.MaxPooling2D(),                                   # pooling layer: halves height and width
            L.SpatialDropout2D(0.1),
        ]

    def _build(self):
        from tensorflow import keras
        L = keras.layers
        model = keras.Sequential(
            [L.Input((self.img_size, self.img_size, 3)),
             # ---- augmentation (active only while training) ----
             L.RandomFlip("horizontal"),
             L.RandomTranslation(0.05, 0.05),
             L.RandomZoom(0.1),
             L.RandomBrightness(0.2, value_range=(0, 255)),
             L.RandomContrast(0.2),
             L.Rescaling(1 / 255.0)]                            # pixels 0-255 -> 0-1
            + self._block(L, 32) + self._block(L, 64) + self._block(L, 128)
            + [L.GlobalAveragePooling2D(),                      # pooling layer: one number per feature map
               L.Dropout(0.4),
               L.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4)),
               L.Dropout(0.3),
               L.Dense(self.n_classes, activation="softmax")])
        model.compile(optimizer=keras.optimizers.AdamW(1e-3, weight_decay=1e-4),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    @staticmethod
    def _block_split(n, val_frac=0.15, chunk=30, seed=42):
        """Choose validation samples as whole chunks of neighbouring crops (like whole video clips)."""
        rng = np.random.RandomState(seed)
        n_chunks = int(np.ceil(n / chunk))
        val_chunks = rng.choice(n_chunks, max(1, int(round(n_chunks * val_frac))), replace=False)
        is_val = np.isin(np.arange(n) // chunk, val_chunks)
        return np.where(~is_val)[0], np.where(is_val)[0]

    def fit(self, X, y):
        from tensorflow import keras
        from sklearn.utils.class_weight import compute_class_weight
        keras.utils.set_random_seed(self.seed)
        y = np.asarray(y)
        tr, va = self._block_split(len(X), seed=self.seed)
        classes = np.unique(y[tr])
        weights = compute_class_weight("balanced", classes=classes, y=y[tr])   # handle class imbalance
        self.model = self._build()
        callbacks = [
            keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5),
        ]
        self.history = self.model.fit(
            X[tr], y[tr], validation_data=(X[va], y[va]), epochs=self.epochs, batch_size=self.batch_size,
            class_weight=dict(zip(classes, weights)), callbacks=callbacks, verbose=0).history
        return self

    def predict_proba(self, X):
        return self.model.predict(X, verbose=0)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


# ----------------------------------------------------------------------
# 5. DEPLOYMENT HELPERS
# ----------------------------------------------------------------------
def save_artifacts(models, meta, model_dir="models"):
    """Save every trained model + a small meta.json (class names, best model ...)."""
    import joblib
    os.makedirs(model_dir, exist_ok=True)
    for name, model in models.items():
        if isinstance(model, KerasCNN):
            model.model.save(os.path.join(model_dir, "cnn_model.keras"))
        else:
            joblib.dump(model, os.path.join(model_dir, f"{name.lower().replace(' ', '_')}_model.joblib"))
    with open(os.path.join(model_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def load_artifacts(model_dir="models"):
    """Load meta.json and every model that exists in `model_dir`.
    Returns (models_dict, meta, kinds_dict)."""
    import joblib
    meta_path = os.path.join(model_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError("No trained models found - run the notebook first (Step 8 saves them).")
    with open(meta_path) as f:
        meta = json.load(f)
    models, kinds = {}, {}
    for name in meta["model_names"]:
        if name == "CNN":
            from tensorflow import keras
            cnn = KerasCNN(n_classes=len(meta["class_names"]))
            cnn.model = keras.models.load_model(os.path.join(model_dir, "cnn_model.keras"))
            models[name], kinds[name] = cnn, "images"
        else:
            models[name] = joblib.load(os.path.join(model_dir, f"{name.lower().replace(' ', '_')}_model.joblib"))
            kinds[name] = "features"
    return models, meta, kinds


def predict_proba_crop(model, kind, crop_rgb):
    """Class probabilities for ONE swimmer crop (uint8 RGB image)."""
    crop = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = np.array([crop]) if kind == "images" else extract_features([crop])
    return model.predict_proba(x)[0]
