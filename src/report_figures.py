"""Extra figures for the final report: pipeline, architectures, Grad-CAM, RF feature importance.
Uses the frozen final models only; nothing is trained or selected here.

Usage: python src/report_figures.py [diagrams] [samples] [rf] [gradcam]
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import make_figures as mf
from common import CLASSES, RESULTS, ROOT

FINAL = RESULTS / "final"
OUT = FINAL / "figures"
CFG = json.loads((FINAL / "config.json").read_text())
INK, EDGE = "#191919", "#7a8794"
FILL = {"data": "#eef2f6", "net": "#dbe9fa", "head": "#fde6d9", "out": "#d9f3ec"}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white", dpi=220)
    plt.close(fig)


def box(ax, x, y, w, h, text, kind, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=FILL[kind], ec=EDGE, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.35,
            fontweight="bold" if bold else "normal")


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.1, color="#4a5560", shrinkA=1, shrinkB=1))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w + 0.06), ax.set_ylim(0, h), ax.axis("off")
    ax.set_position([0, 0, 1, 1])
    return fig, ax


def pipeline():
    fig, ax = canvas(7.2, 2.75)
    top = ["xBD tiles +\nbuilding polygons", "Filtering\n(un-classified,\n< 50 px²)", "Tile-level split\n70 / 15 / 15,\nby disaster",
           "Paired crops\n75% margin,\n128 × 128"]
    for i, t in enumerate(top):
        box(ax, 0.05 + i * 1.83, 1.7, 1.5, 0.95, t, "data")
        if i:
            arrow(ax, (0.05 + i * 1.83 - 0.33, 2.175), (0.05 + i * 1.83, 2.175))
    bot = [("Tuning, ranked by\nvalidation macro-F1", "head"), ("Settings frozen", "head"),
           ("Final training\n(3 models × 3 seeds)", "net"), ("Official test,\nevaluated once", "out")]
    for i, (t, k) in enumerate(bot):
        box(ax, 0.05 + i * 1.83, 0.15, 1.5, 0.85, t, k)
        if i:
            arrow(ax, (0.05 + i * 1.83 - 0.33, 0.575), (0.05 + i * 1.83, 0.575))
    ax.plot([6.29, 6.29, 0.8], [1.7, 1.35, 1.35], color="#4a5560", lw=1.1, solid_joinstyle="round")
    arrow(ax, (0.8, 1.35), (0.8, 1.0))
    save(fig, "rep_pipeline.png")


def architectures():
    fig, ax = canvas(7.2, 3.9)
    head = [("Dense 256\nReLU", 0.85), ("Dropout\n0.3", 0.75), ("Dense 4\nSoftmax", 0.85)]

    def tail(x, y):
        for i, (t, w) in enumerate(head):
            box(ax, x, y, w, 0.62, t, "out" if i == 2 else "head", 7.5)
            if i < 2:
                arrow(ax, (x + w, y + 0.31), (x + w + 0.2, y + 0.31))
            x += w + 0.2

    ax.text(0.05, 3.72, "CNN-A (post-disaster image only)", fontsize=9, fontweight="bold", color=INK, va="center")
    box(ax, 0.05, 2.8, 1.05, 0.62, "Post crop\n128 × 128 × 3", "data", 7.5)
    box(ax, 1.35, 2.8, 1.35, 0.62, "ResNet-18\n+ global avg. pool", "net", 7.5)
    box(ax, 2.95, 2.8, 1.2, 0.62, "f_post\n512", "data", 7.5)
    for a, b in ((1.1, 1.35), (2.7, 2.95), (4.15, 4.35)):
        arrow(ax, (a, 3.11), (b, 3.11))
    tail(4.35, 2.8)
    ax.plot([0.05, 7.15], [2.45, 2.45], color=mf.GRID, lw=1)
    ax.text(0.05, 2.2, "CNN-B (Siamese, pre- and post-disaster images)", fontsize=9, fontweight="bold", color=INK, va="center")
    for y, t in ((1.25, "Pre crop"), (0.1, "Post crop")):
        box(ax, 0.05, y, 1.05, 0.62, f"{t}\n128 × 128 × 3", "data", 7.5)
        box(ax, 1.35, y, 1.35, 0.62, "ResNet-18\n+ global avg. pool", "net", 7.5)
        arrow(ax, (1.1, y + 0.31), (1.35, y + 0.31))
    ax.plot([2.025, 2.025], [0.72, 1.25], color="#4a5560", lw=1.1, ls=(0, (3, 2)))
    ax.text(1.95, 0.985, "shared weights", fontsize=7.5, color=mf.TXT2, va="center", ha="right")
    box(ax, 2.95, 0.55, 1.2, 0.87, "f_pre, f_post,\n|f_post − f_pre|\n3 × 512 = 1536", "data", 7.5)
    arrow(ax, (2.7, 1.5), (2.95, 1.2))
    arrow(ax, (2.7, 0.47), (2.95, 0.77))
    arrow(ax, (4.15, 0.985), (4.35, 0.985))
    tail(4.35, 0.675)
    save(fig, "rep_architectures.png")


def samples():
    """Same buildings as progress-report Figure 1, with the final 75% margin."""
    m = mf.load_meta("train")
    X = np.load(ROOT / "data" / CFG["crops"] / "train.npy", mmap_mode="r")
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(4, 6, figsize=(7.2, 5.0))
    for c in range(4):
        ids = rng.choice(np.where((m.label == c) & (m.area > 400))[0], 3, replace=False)
        for k, i in enumerate(ids):
            for q in range(2):
                a = ax[c, 2 * k + q]
                a.imshow(X[i, q])
                a.set_xticks([]), a.set_yticks([])
                for s in a.spines.values():
                    s.set_visible(False)
                if c == 0:
                    a.set_title(["pre", "post"][q], fontsize=8, fontweight="normal", color=mf.TXT2)
            ax[c, 2 * k].set_xlabel(m.disaster[i], fontsize=6.5, color=mf.TXT2, loc="left")
        ax[c, 0].set_ylabel(mf.SHORT[c], fontsize=8)
    fig.subplots_adjust(wspace=0.05, hspace=0.18)
    save(fig, "rep_samples.png")


def rf():
    import joblib
    imp = np.mean([joblib.load(FINAL / f"rf_seed{s}" / "rf.joblib").feature_importances_ for s in CFG["seeds"]], 0)
    # order defined in train_rf.features(): stats 18, hist pre/post/|diff| 48 each, HOG post / |diff| 324 each
    g = {}
    names = ["mean pre", "mean post", "mean diff", "std pre", "std post", "std diff"]
    for i, n in enumerate(names):
        g[n] = imp[3 * i:3 * i + 3]
    for i, n in enumerate(["histogram pre", "histogram post", "|histogram diff|"]):
        g[n] = imp[18 + 48 * i:66 + 48 * i]
    g["HOG post"], g["|HOG diff|"] = imp[162:486], imp[486:810]
    assert len(imp) == 810 and abs(sum(v.sum() for v in g.values()) - 1) < 1e-6
    groups = {"Post image: colour": ["mean post", "std post", "histogram post"], "Post image: HOG": ["HOG post"],
              "Pre image: colour": ["mean pre", "std pre", "histogram pre"],
              "Change: colour": ["mean diff", "std diff", "|histogram diff|"], "Change: HOG": ["|HOG diff|"]}
    res = {k: dict(share=float(sum(g[n].sum() for n in v)), n_features=int(sum(len(g[n]) for n in v))) for k, v in groups.items()}
    (FINAL / "rf_importance.json").write_text(json.dumps(res, indent=2))
    print(res)


def gradcam():
    import pandas as pd
    import torch
    from train_cnn import MEAN, STD, PostOnly, Siamese
    sp, seed = "official_test", CFG["seeds"][0]
    m = pd.read_csv(ROOT / "data" / CFG["crops"] / f"{sp}.csv")
    X = np.load(ROOT / "data" / CFG["crops"] / f"{sp}.npy", mmap_mode="r")
    nets = {}
    for tag, cls in (("cnn_a", PostOnly), ("cnn_b", Siamese)):
        n = cls()
        n.load_state_dict(torch.load(FINAL / f"{tag}_seed{seed}" / "best.pt", map_location="cpu", weights_only=True))
        nets[tag] = n.eval()

    def cam(net, i):
        keep = {}
        h = net.enc.layer4.register_forward_hook(lambda _m, _i, o: (o.retain_grad(), keep.update(a=o))[0])
        x = (torch.from_numpy(np.array(X[i])).permute(0, 3, 1, 2)[None].float() - MEAN) / STD
        out = net(x)
        k = int(out.argmax())
        out[0, k].backward()
        h.remove()
        a, g = keep["a"][-1], keep["a"].grad[-1]                 # last item = post image in both networks
        c = torch.relu((g.mean((1, 2), keepdim=True) * a).sum(0))
        c = torch.nn.functional.interpolate(c[None, None], (128, 128), mode="bilinear", align_corners=False)[0, 0]
        net.zero_grad()
        return k, (c / (c.max() + 1e-9)).detach().numpy()

    rng = np.random.default_rng(1)       # random draw; not hand-picked
    rows = [rng.choice(np.where((m.label == c) & (m.area > 400))[0], 2, replace=False) for c in range(4)]
    fig, ax = plt.subplots(4, 8, figsize=(7.2, 4.15))
    for c, ids in enumerate(rows):
        for j, i in enumerate(ids):
            pics = [(X[i, 0], None, "pre"), (X[i, 1], None, "post")]
            for tag, n in (("cnn_a", "CNN-A"), ("cnn_b", "CNN-B")):
                k, h = cam(nets[tag], i)
                pics.append((X[i, 1], h, n, mf.SHORT[k], k == c))
            for q, p in enumerate(pics):
                a = ax[c, 4 * j + q]
                a.imshow(p[0])
                if p[1] is not None:
                    a.imshow(p[1], cmap="inferno", alpha=0.5, vmin=0, vmax=1)
                    a.set_xlabel(("✓ " if p[4] else "✗ ") + p[3], fontsize=6.5, labelpad=2, fontfamily="DejaVu Sans")
                a.set_xticks([]), a.set_yticks([])
                for s in a.spines.values():
                    s.set_visible(False)
                if c == 0:
                    a.set_title(p[2], fontsize=8, fontweight="normal")
        ax[c, 0].set_ylabel(mf.SHORT[c], fontsize=8)
    fig.subplots_adjust(wspace=0.06, hspace=0.24)
    for r in ax:                                                 # gap between the two examples
        for a in r[4:]:
            b = a.get_position()
            a.set_position([b.x0 + 0.02, b.y0, b.width, b.height])
    save(fig, "rep_gradcam.png")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["diagrams", "samples", "rf", "gradcam"]
    if "diagrams" in todo:
        pipeline(), architectures()
    if "samples" in todo:
        samples()
    if "rf" in todo:
        rf()
    if "gradcam" in todo:
        gradcam()
