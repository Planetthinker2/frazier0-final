import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split

CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def load_fer_csv(csv_path):
    
    df = pd.read_csv(csv_path)
    x = np.stack([np.array(p.split(), dtype=np.uint8).reshape(48, 48)
                  for p in df["pixels"]])[..., None]
    y = df["emotion"].values.astype(np.int64)
    usage = df["Usage"].values
    train = usage == "Training"
    test = np.isin(usage, ["PublicTest", "PrivateTest"])
    return (x[train], y[train]), (x[test], y[test])


def load_fer_folders(root):
    
    from PIL import Image

    def _load(split):
        imgs, labels = [], []
        for idx, name in enumerate(CLASS_NAMES):
            folder = os.path.join(root, split, name)
            for fname in sorted(os.listdir(folder)):
                img = Image.open(os.path.join(folder, fname)).convert("L")
                imgs.append(np.array(img, dtype=np.uint8))
                labels.append(idx)
        return np.stack(imgs)[..., None], np.array(labels, dtype=np.int64)

    return _load("train"), _load("test")


def make_val_split(x_train, y_train, val_frac=0.1, seed=42):
    
    return train_test_split(x_train, y_train, test_size=val_frac,
                            stratify=y_train, random_state=seed)


def print_class_counts(name, y):
    
    counts = np.bincount(y, minlength=len(CLASS_NAMES))
    print(f"{name} ({len(y)} images):")
    for cname, c in zip(CLASS_NAMES, counts):
        print(f"  {cname:9s} {c:6d}")


def compute_stats(x_train):
    
    x = x_train.astype("float32") / 255.0
    return float(x.mean()), float(x.std())


def build_augmenter():
    
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.08),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),
    ])


def make_dataset(x, y, mean, std, batch_size=64, training=False,
                 augment=False, transfer=False, seed=42):
    
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    augmenter = build_augmenter() if (training and augment) else None

    def prep(xb, yb):
        xb = tf.cast(xb, tf.float32) / 255.0
        if augmenter is not None:
            xb = augmenter(xb, training=True)
        if transfer:
            xb = tf.image.grayscale_to_rgb(xb)
            xb = tf.image.resize(xb, (224, 224))
            xb = xb * 2.0 - 1.0
        else:
            xb = (xb - mean) / std
        return xb, yb

    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)