import glob
import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from src.data import CLASS_NAMES

LABELS = list(range(len(CLASS_NAMES)))


def evaluate_model(y_true, logits):
    """Accuracy, macro-F1, top-5 accuracy and per-class F1 from logits."""
    y_pred = logits.argmax(1)
    top5_idx = np.argsort(logits, axis=1)[:, -5:]
    top5 = float(np.mean([y in row for y, row in zip(y_true, top5_idx)]))
    per_class = f1_score(y_true, y_pred, average=None, labels=LABELS, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                   labels=LABELS, zero_division=0)),
        "top5": top5,
        "per_class_f1": {n: float(v) for n, v in zip(CLASS_NAMES, per_class)},
    }


def measure_latency(model, batch_size=1, runs=30, warmup=5):
    """Average inference time in ms per image."""
    x = tf.random.uniform((batch_size,) + tuple(model.input_shape[1:]))
    for _ in range(warmup):
        model(x, training=False)
    start = time.perf_counter()
    for _ in range(runs):
        model(x, training=False)
    return (time.perf_counter() - start) / runs / batch_size * 1000.0


def plot_confusion_matrix(y_true, y_pred, path, title="Confusion matrix (row-normalised)"):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS, normalize="true")
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_history(hist_df, path):
    """Training curves: loss and macro-F1 for train vs validation."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for col in ["loss", "val_loss"]:
        ax[0].plot(hist_df[col], label=col)
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    for col in ["macro_f1", "val_macro_f1"]:
        ax[1].plot(hist_df[col], label=col)
    ax[1].set_title("Macro-F1"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_per_class_f1(per_class, path):
    plt.figure(figsize=(7, 4))
    plt.bar(list(per_class.keys()), list(per_class.values()))
    plt.ylabel("F1"); plt.title("Per-class F1 (test)"); plt.xticks(rotation=30)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def summarize_runs(results_dir="results", out_md="results/summary.md"):
    """Collect every results/<run>/metrics.json into one markdown table."""
    cols = ["run", "accuracy", "macro_f1", "top5", "params", "size_mb", "latency_ms_bs1"]
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*", "metrics.json"))):
        with open(f) as fh:
            r = json.load(fh)
        rows.append({k: r[k] for k in cols})
    if not rows:
        print("No results found."); return
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |"
              for row in df.itertuples(index=False)]
    with open(out_md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    summarize_runs()