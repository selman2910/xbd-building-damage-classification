"""Shared paths, data loading and evaluation helpers (same metrics for every model)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             ConfusionMatrixDisplay)

ROOT = Path(__file__).resolve().parents[1]
_no = ROOT / "student_no.txt"                       # local file, not published
STUDENT_NO = _no.read_text().strip() if _no.exists() else "00000000"
CROPS = ROOT / "data" / "crops"
RESULTS = ROOT / "results"
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
SEED = 42


def load_meta(split):
    return pd.read_csv(CROPS / f"{split}.csv")


def load_crops(split):
    return np.load(CROPS / f"{split}.npy", mmap_mode="r")


def class_weights(y, n=4):
    """Balanced weights computed on TRAINING labels only: N / (K * n_k)."""
    counts = np.bincount(y, minlength=n)
    return len(y) / (n * counts)


def evaluate(name, split, y_true, y_pred, meta):
    """Compute macro-F1, per-class report, confusion matrix, per-disaster macro-F1; save to results/."""
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    rep = classification_report(y_true, y_pred, labels=range(4), target_names=CLASSES,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(4))
    per_dis = {}
    np.save(out / f"pred_{split}.npy", y_pred)
    for dis, g in meta.groupby("disaster"):
        idx = g.index.to_numpy()
        present = np.unique(y_true[idx])  # macro over classes that actually occur in this disaster
        per_dis[dis] = dict(n=int(len(idx)), classes_present=[CLASSES[c] for c in present],
                            macro_f1=float(f1_score(y_true[idx], y_pred[idx], labels=present,
                                                    average="macro", zero_division=0)),
                            accuracy=float((y_true[idx] == y_pred[idx]).mean()))
    res = dict(model=name, split=split,
               macro_f1=float(f1_score(y_true, y_pred, labels=range(4), average="macro", zero_division=0)),
               accuracy=float((y_true == y_pred).mean()),
               per_class={c: {k: float(rep[c][k]) for k in ["precision", "recall", "f1-score", "support"]}
                          for c in CLASSES},
               confusion_matrix=cm.tolist(), per_disaster=per_dis)
    (out / f"metrics_{split}.json").write_text(json.dumps(res, indent=2))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm / cm.sum(1, keepdims=True), display_labels=CLASSES).plot(
        ax=ax, values_format=".2f", cmap="Blues", colorbar=False)
    ax.set_title(f"{name} – {split} (row-normalized)")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out / f"confusion_{split}.png", dpi=130)
    plt.close(fig)
    print(f"[{name}/{split}] macro-F1={res['macro_f1']:.4f} acc={res['accuracy']:.4f}")
    print("  recall: " + ", ".join(f"{c}={res['per_class'][c]['recall']:.3f}" for c in CLASSES))
    return res
