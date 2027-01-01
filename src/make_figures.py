"""Static report figures (PNG) from data/crops/*.csv and results/*/metrics_*.json.

Usage: python src/make_figures.py   ->  results/figures/fig*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLASSES, RESULTS, load_crops, load_meta

OUT = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Validated reference palette (light mode): categorical slots 1-3, ordinal blue ramp 250/400/550/700
MODEL_COL = {"Random Forest": "#257de0", "CNN-A (post)": "#f47230", "CNN-B (Siamese)": "#00b894"}
MODEL_KEY = {"Random Forest": "rf", "CNN-A (post)": "cnn_a_post", "CNN-B (Siamese)": "cnn_b_siamese"}
ORD = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]           # no -> minor -> major -> destroyed
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
SHORT = ["no damage", "minor", "major", "destroyed"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "text.color": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 200,
    "lines.linewidth": 2,
})


def metrics(key, split="test"):
    return json.loads((RESULTS / key / f"metrics_{split}.json").read_text())


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Fig 1 – sample pre/post crops, one row per class --------------------------------------------
def fig_samples():
    X, m = load_crops("train"), load_meta("train")
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(4, 6, figsize=(7.2, 5.0))
    for c in range(4):
        ids = rng.choice(np.where((m.label == c) & (m.area > 400))[0], 3, replace=False)
        for k, i in enumerate(ids):
            for p in range(2):
                a = ax[c, 2 * k + p]
                a.imshow(X[i, p])
                a.set_xticks([]), a.set_yticks([])
                for s in a.spines.values():
                    s.set_visible(False)
                if c == 0:
                    a.set_title("pre" if p == 0 else "post", fontsize=8, fontweight="normal", color=TXT2)
                if p == 1:
                    a.text(0, -0.06, m.disaster[i], transform=a.transAxes, fontsize=6.5, color=TXT2,
                           ha="center", va="top")
        ax[c, 0].set_ylabel(SHORT[c], fontsize=9, fontweight="bold", rotation=90)
    fig.subplots_adjust(wspace=0.04, hspace=0.28)
    save(fig, "fig1_samples.png")


# Fig 2 – class share per disaster (training split), 100% stacked bars ------------------------
def fig_distribution():
    m = load_meta("train")
    tab = m.groupby(["disaster", "label"]).size().unstack(fill_value=0)
    tab.loc["ALL (train)"] = tab.sum()
    n = tab.sum(1)
    share = tab.div(n, axis=0)
    order = list(share.drop("ALL (train)").sort_values(0).index) + ["ALL (train)"]
    share, n = share.loc[order], n.loc[order]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    left = np.zeros(len(share))
    y = np.arange(len(share))
    for c in range(4):
        ax.barh(y, share[c], left=left, color=ORD[c], edgecolor="white", linewidth=1, height=0.72,
                label=SHORT[c])
        left += share[c].to_numpy()
    ax.set_yticks(y, [f"{d}  (n={n[d]:,})" for d in share.index])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.invert_yaxis()
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig2_class_distribution.png")


# Fig 3 – training curves ---------------------------------------------------------------------
def fig_curves():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for name in ["CNN-A (post)", "CNN-B (Siamese)"]:
        h = pd.read_csv(RESULTS / MODEL_KEY[name] / "history.csv")
        col = MODEL_COL[name]
        ax[0].plot(h.epoch, h.val_macro_f1, "-o", color=col, ms=4, label=name)
        b = h.val_macro_f1.idxmax()
        ax[0].plot(h.epoch[b], h.val_macro_f1[b], "o", ms=9, mfc="none", mec=col, mew=1.5)
        ax[1].plot(h.epoch, h.train_loss, "--", color=col, lw=1.5)
        ax[1].plot(h.epoch, h.val_loss, "-", color=col, label=name)
    ax[0].set(xlabel="epoch", ylabel="validation macro-F1", title="Validation macro-F1 (circle = kept)")
    ax[1].set(xlabel="epoch", ylabel="weighted CE loss", title="Loss (solid = val, dashed = train)")
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_xticks(range(1, 9))
    ax[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig3_training_curves.png")


# Fig 4 – per-class F1 on test ----------------------------------------------------------------
def fig_per_class():
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    w = 0.26
    x = np.arange(5)
    for k, name in enumerate(MODEL_COL):
        r = metrics(MODEL_KEY[name])
        vals = [r["per_class"][c]["f1-score"] for c in CLASSES] + [r["macro_f1"]]
        bars = ax.bar(x + (k - 1) * w, vals, w * 0.92, color=MODEL_COL[name], label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color=TXT)
    ax.set_xticks(x, SHORT + ["macro-F1"])
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.axvline(3.5, color="#bdbdbd", lw=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (test)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    save(fig, "fig4_per_class_f1.png")


# Fig 5 – confusion matrices ------------------------------------------------------------------
def fig_confusion():
    names = ["Random Forest", "CNN-A (post)", "CNN-B (Siamese)"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    for a, name in zip(ax, names):
        cm = np.array(metrics(MODEL_KEY[name])["confusion_matrix"], dtype=float)
        cm = cm / cm.sum(1, keepdims=True)
        a.imshow(cm, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                       color="white" if cm[i, j] > 0.55 else TXT)
        a.set_xticks(range(4), ["none", "minor", "major", "destr."], fontsize=7)
        a.set_yticks(range(4), ["none", "minor", "major", "destr."] if a is ax[0] else [], fontsize=7)
        a.set_title(name, fontsize=9)
        a.set_xlabel("predicted", fontsize=8)
        for s in a.spines.values():
            s.set_visible(False)
        a.tick_params(length=0)
    ax[0].set_ylabel("true", fontsize=8)
    fig.tight_layout()
    save(fig, "fig5_confusion.png")


# Fig 6 – per-disaster macro-F1 ---------------------------------------------------------------
def fig_per_disaster():
    res = {n: metrics(MODEL_KEY[n])["per_disaster"] for n in MODEL_COL}
    dis = sorted(res["CNN-B (Siamese)"], key=lambda d: -res["CNN-B (Siamese)"][d]["macro_f1"])
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    h = 0.26
    y = np.arange(len(dis))
    for k, n in enumerate(MODEL_COL):
        ax.barh(y + (k - 1) * h, [res[n][d]["macro_f1"] for d in dis], h * 0.9, color=MODEL_COL[n], label=n)
    ax.set_yticks(y, [f"{d}  (n={res['CNN-B (Siamese)'][d]['n']:,})" for d in dis])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro-F1 over classes present in the disaster (test)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    save(fig, "fig6_per_disaster.png")


if __name__ == "__main__":
    for f in [fig_samples, fig_distribution, fig_curves, fig_per_class, fig_confusion, fig_per_disaster]:
        f()
        print("ok", f.__name__)
