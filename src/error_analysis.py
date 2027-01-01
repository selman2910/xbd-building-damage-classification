"""Error analysis and final figures from the saved probabilities (no model is run here).

Usage: python src/error_analysis.py official_test   ->  results/final/figures/*.png, error_analysis.json
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_figures as mf                       # shared style (rcParams, colours)
from common import CLASSES, RESULTS, ROOT

FINAL = RESULTS / "final"
OUT = FINAL / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((FINAL / "config.json").read_text())
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "official_test"
TAGS = {"rf": "Random Forest", "cnn_a": "CNN-A (post)", "cnn_b": "CNN-B (Siamese)"}
MARK = {"rf": "s", "cnn_a": "o", "cnn_b": "D"}
COL = {t: mf.MODEL_COL[n] for t, n in TAGS.items()}
E = {s: json.loads((FINAL / f"eval_{s}.json").read_text()) for s in ("val", "test", SPLIT)}
R = E[SPLIT]
SEEDS = CFG["seeds"]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_overview():
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    names = {"val": "validation", "test": "internal test", "official_test": "official test (used once)"}
    for i, s in enumerate(E):
        for k, t in enumerate(TAGS):
            y = i + (k - 1) * 0.22
            a = E[s]["summary"][t]
            ax.plot(a["macro_f1_ci95"], [y, y], color=COL[t], lw=2, alpha=0.45, solid_capstyle="round")
            ax.scatter([E[s]["runs"][f"{t}_seed{q}"]["macro_f1"] for q in SEEDS], [y] * len(SEEDS), s=16, color=COL[t],
                       marker=MARK[t], edgecolor="white", linewidth=0.6, zorder=3, label=TAGS[t] if i == 0 else None)
            ax.text(a["macro_f1_ci95"][1] + 0.006, y, f"{a['macro_f1']['mean']:.3f}", va="center", fontsize=7.5)
        ax.plot([E[s]["majority"]["macro_f1"]] * 2, [i - 0.33, i + 0.33], color="#8a8a8a", lw=1.5, ls=":",
                label="Majority class" if i == 0 else None)
    ax.set_yticks(range(3), [f"{names[s]}\n(n={E[s]['n']:,})" for s in E])
    ax.invert_yaxis()
    ax.set_xlim(0.15, 0.88)
    ax.set_xlabel("macro-F1 (points = seeds, bar = 95% tile-bootstrap interval)")
    ax.grid(axis="x", color=mf.GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    save(fig, "final1_overview.png")


def fig_per_class():
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(4)
    for k, t in enumerate(TAGS):
        a = R["summary"][t]["f1"]
        b = ax.bar(x + (k - 1) * 0.26, a["mean"], 0.24, color=COL[t], label=TAGS[t], yerr=a["std"],
                   error_kw=dict(lw=1, ecolor="#444444"))
        for r, v, e in zip(b, a["mean"], a["std"]):
            ax.text(r.get_x() + 0.12, v + e + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, mf.SHORT)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (mean ± std, 3 seeds)")
    ax.grid(axis="y", color=mf.GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    save(fig, "final2_per_class.png")


def fig_confusion():
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    lab = ["none", "minor", "major", "destr."]
    for a, t in zip(ax, TAGS):
        cm = sum(np.array(R["runs"][f"{t}_seed{s}"]["cm"], float) for s in SEEDS)
        cm /= cm.sum(1, keepdims=True)
        a.imshow(cm, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 0.55 else mf.TXT)
        a.set_xticks(range(4), lab, fontsize=7)
        a.set_yticks(range(4), lab if t == "rf" else [""] * 4, fontsize=7)
        a.set_title(TAGS[t], fontsize=9)
        a.set_xlabel("predicted", fontsize=8)
        a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
    ax[0].set_ylabel("true", fontsize=8)
    fig.tight_layout()
    save(fig, "final3_confusion.png")


def fig_disaster():
    pd_ = {t: R["summary"][t]["per_disaster"] for t in TAGS}
    dis = sorted(pd_["cnn_b"], key=lambda d: -pd_["cnn_b"][d]["macro_f1"])
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, d in enumerate(dis):
        v = [pd_[t][d]["macro_f1"] for t in TAGS]
        ax.plot([min(v), max(v)], [i, i], color="#d0d0d0", lw=1.5, zorder=1)
    for t in TAGS:
        ax.scatter([pd_[t][d]["macro_f1"] for d in dis], range(len(dis)), s=42, color=COL[t], marker=MARK[t],
                   edgecolor="white", linewidth=1, label=TAGS[t], zorder=3)
    ax.set_yticks(range(len(dis)), [f"{d}  ({pd_['cnn_b'][d]['n_damaged']:,} damaged of {pd_['cnn_b'][d]['n']:,})" for d in dis])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro-F1 over the classes present in the disaster (mean of 3 seeds)")
    ax.grid(axis="x", color=mf.GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    save(fig, "final4_per_disaster.png")


def fig_curves():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for t in ("cnn_a", "cnn_b"):
        for i, s in enumerate(SEEDS):
            h = pd.read_csv(FINAL / f"{t}_seed{s}" / "history.csv")
            ax[0].plot(h.epoch, h.val_macro_f1, color=COL[t], lw=1.5, marker=MARK[t], ms=3.5, label=TAGS[t] if i == 0 else None)
            ax[1].plot(h.epoch, h.val_loss, color=COL[t], lw=1.5)
            ax[1].plot(h.epoch, h.train_loss, color=COL[t], lw=1.2, ls="--")
    ax[0].set(xlabel="epoch", ylabel="macro-F1", title="Validation macro-F1 (3 seeds)")
    ax[1].set(xlabel="epoch", ylabel="cross-entropy", title="Loss (solid = val, dashed = train)")
    for a in ax:
        a.grid(axis="y", color=mf.GRID, lw=0.8)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "final5_curves.png")


def size_and_gallery():
    folder = ROOT / "data" / CFG["crops"]
    m = pd.read_csv(folder / f"{SPLIT}.csv")
    z = np.load(FINAL / f"probs_{SPLIT}.npz")
    y = m.label.to_numpy()
    q = pd.qcut(m.area, 4, labels=False).to_numpy()
    edges = np.quantile(m.area, [0, .25, .5, .75, 1])
    names = [f"{edges[i]:.0f}–{edges[i + 1]:.0f}" for i in range(4)]
    from sklearn.metrics import f1_score
    out = dict(area_bins_px2=names)
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    for t in TAGS:
        P = [z[f"{t}_seed{s}"].argmax(1) for s in SEEDS]
        out[f"{t}_macro_f1_by_size"] = v = [float(np.mean([f1_score(y[q == k], p[q == k], average="macro") for p in P])) for k in range(4)]
        ax.plot(range(4), v, color=COL[t], marker=MARK[t], ms=6, label=TAGS[t])
        c = np.array([R["runs"][f"{t}_seed{s}"]["cm"] for s in SEEDS], float).sum(0)
        err = c.sum() - np.trace(c)
        out[f"{t}_errors"] = dict(
            adjacent_share=float(sum(c[i, j] for i in range(4) for j in range(4) if abs(i - j) == 1) / err),
            false_alarm_rate=float(1 - c[0, 0] / c[0].sum()), missed_damage_rate=float(c[1:, 0].sum() / c[1:].sum()),
            major_as_minor=float(c[2, 1] / c[2].sum()), major_as_none=float(c[2, 0] / c[2].sum()),
            minor_as_none=float(c[1, 0] / c[1].sum()))
    ax.set_xticks(range(4), names)
    ax.set(xlabel="building area quartile (px²)", ylabel="macro-F1", ylim=(0, 1))
    ax.grid(axis="y", color=mf.GRID, lw=0.8)
    ax.legend(fontsize=7.5, ncol=3, loc="lower left", bbox_to_anchor=(-0.1, 1.0), columnspacing=1)
    save(fig, "final6_size.png")

    # Gallery: random (seeded) buildings that ALL CNN-B seeds got wrong, for the most common confusions
    PB = np.stack([z[f"cnn_b_seed{s}"].argmax(1) for s in SEEDS])
    same = (PB == PB[0]).all(0)
    out["cnn_b_seed_agreement"] = float(same.mean())
    X = np.load(folder / f"{SPLIT}.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    pairs = [(0, 1), (2, 1), (1, 0), (3, 0)]
    fig, ax = plt.subplots(4, 6, figsize=(7.2, 5.1))
    for r, (tr, pr) in enumerate(pairs):
        c = np.where(same & (y == tr) & (PB[0] == pr) & (m.area.to_numpy() > 200))[0]
        for k, i in enumerate(rng.choice(c, min(3, len(c)), replace=False)):
            for p in range(2):
                a = ax[r, 2 * k + p]
                a.imshow(X[i, p])
                if r == 0:
                    a.set_title(["pre", "post"][p], fontsize=8, fontweight="normal", color=mf.TXT2)
                if p == 1:
                    a.text(0, -0.06, m.disaster[i], transform=a.transAxes, fontsize=6.5, color=mf.TXT2, ha="center", va="top")
        ax[r, 0].set_ylabel(f"true: {mf.SHORT[tr]}\npred: {mf.SHORT[pr]}", fontsize=6.5)
    for a in ax.ravel():
        a.set_xticks([]), a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(wspace=0.04, hspace=0.28)
    save(fig, "final7_errors.png")
    (FINAL / "error_analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    for f in (fig_overview, fig_per_class, fig_confusion, fig_disaster, fig_curves, size_and_gallery):
        f()
