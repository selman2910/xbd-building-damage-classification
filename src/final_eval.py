"""Final evaluation of all seeds on one split; mean +/- std, tile-level bootstrap, paired CNN-B minus CNN-A.

Usage: python src/final_eval.py val | test | official_test
official_test is the untouched xView2 test archive. It runs once: the script refuses to run again
if results/final/eval_official_test.json exists.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset

from common import CLASSES, RESULTS, ROOT
from train_cnn import PostOnly, Siamese, MEAN, STD

FINAL = RESULTS / "final"
CFG = json.loads((FINAL / "config.json").read_text())


class Crops(Dataset):
    def __init__(self, path):
        self.path, self.n, self.mm = path, len(np.load(path, mmap_mode="r")), None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        return torch.from_numpy(np.array(self.mm[i])).permute(0, 3, 1, 2)


def tta_views(x, on):
    if not on:
        return [x]
    v = [torch.rot90(x, k, (3, 4)) for k in range(4)]
    return v + [t.flip(4) for t in v]


@torch.no_grad()
def cnn_probs(models, path, tta):
    """One pass over the data for all models; returns {name: (N, 4) probabilities}."""
    out = {n: [] for n in models}
    dl = DataLoader(Crops(path), batch_size=256, num_workers=6, pin_memory=True)
    for x in dl:
        x = (x.cuda(non_blocking=True).float() - MEAN.cuda()) / STD.cuda()
        for n, m in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = sum(m(v).float().softmax(1) for v in tta_views(x, tta))
            out[n].append((p / p.sum(1, keepdim=True)).cpu())
    return {n: torch.cat(v).numpy() for n, v in out.items()}


def f1s(cm):
    """Per-class F1 from confusion matrices of shape (..., 4, 4)."""
    tp = np.einsum("...ii->...i", cm)
    return 2 * tp / np.maximum(cm.sum(-1) + cm.sum(-2), 1)


def scores(y, p):
    cm = confusion_matrix(y, p, labels=range(4))
    f = f1s(cm)
    return dict(macro_f1=float(f.mean()), accuracy=float((y == p).mean()), f1=f.tolist(),
                recall=(np.diag(cm) / np.maximum(cm.sum(1), 1)).tolist(),
                precision=(np.diag(cm) / np.maximum(cm.sum(0), 1)).tolist(), cm=cm.tolist())


def tile_cms(y, p, tile_id, n_tiles):
    return np.bincount(tile_id * 16 + y * 4 + p, minlength=n_tiles * 16).reshape(n_tiles, 4, 4)


def main():
    split = sys.argv[1]
    dst = FINAL / f"eval_{split}.json"
    if split == "official_test" and dst.exists():
        sys.exit("official test already evaluated once - refusing to run again")
    folder = ROOT / "data" / CFG["crops"]
    meta = pd.read_csv(folder / f"{split}.csv")
    y = meta.label.to_numpy()
    nets = {}
    for tag, cls in (("cnn_a", PostOnly), ("cnn_b", Siamese)):
        for s in CFG["seeds"]:
            m = cls().cuda().eval()
            m.load_state_dict(torch.load(FINAL / f"{tag}_seed{s}" / "best.pt", map_location="cuda", weights_only=True))
            nets[f"{tag}_seed{s}"] = m.to(memory_format=torch.channels_last)
    probs = cnn_probs(nets, folder / f"{split}.npy", CFG["tta"])
    F = np.load(folder / f"rf_{split}.npy")
    for s in CFG["seeds"]:
        probs[f"rf_seed{s}"] = joblib.load(FINAL / f"rf_seed{s}" / "rf.joblib").predict_proba(F)
    np.savez_compressed(FINAL / f"probs_{split}.npz", **{k: v.astype(np.float32) for k, v in probs.items()})

    pred = {k: v.argmax(1) for k, v in probs.items()}
    res = dict(split=split, n=len(y), tiles=int(meta.tile.nunique()), tta=CFG["tta"], runs={}, summary={})
    res["majority"] = scores(y, np.zeros_like(y))
    for k, p in pred.items():
        res["runs"][k] = scores(y, p)
    tid, _ = pd.factorize(meta.tile)
    n_t = tid.max() + 1
    w = np.random.default_rng(0).multinomial(n_t, np.ones(n_t) / n_t, size=2000)     # tile bootstrap
    boot = {}
    for tag in ("rf", "cnn_a", "cnn_b"):
        runs = [f"{tag}_seed{s}" for s in CFG["seeds"]]
        agg = {}
        for key in ("macro_f1", "accuracy", "f1", "recall", "precision"):
            v = np.array([res["runs"][r][key] for r in runs])
            agg[key] = dict(mean=v.mean(0).tolist(), std=v.std(0, ddof=1).tolist())
        boot[tag] = np.mean([f1s(np.tensordot(w, tile_cms(y, pred[r], tid, n_t), 1)).mean(-1) for r in runs], 0)
        agg["macro_f1_ci95"] = np.percentile(boot[tag], [2.5, 97.5]).tolist()
        per = {}
        for d, g in meta.groupby("disaster"):
            i = g.index.to_numpy()
            pres = np.unique(y[i])
            per[d] = dict(n=len(i), classes=[CLASSES[c] for c in pres], n_damaged=int((y[i] > 0).sum()),
                          macro_f1=float(np.mean([f1s(confusion_matrix(y[i], pred[r][i], labels=range(4)))[pres].mean()
                                                  for r in runs])),
                          damaged_recall=float(np.mean([(pred[r][i][y[i] > 0] > 0).mean() for r in runs]))
                          if (y[i] > 0).any() else None)
        agg["per_disaster"] = per
        agg["ensemble"] = scores(y, np.mean([probs[r] for r in runs], 0).argmax(1))
        res["summary"][tag] = agg
    d = boot["cnn_b"] - boot["cnn_a"]
    seeds = [res["runs"][f"cnn_b_seed{s}"]["macro_f1"] - res["runs"][f"cnn_a_seed{s}"]["macro_f1"] for s in CFG["seeds"]]
    res["b_minus_a"] = dict(per_seed=seeds, mean=float(np.mean(seeds)), ci95=np.percentile(d, [2.5, 97.5]).tolist(),
                            note="95% CI from 2000 tile-level bootstrap resamples, averaged over seeds")
    dst.write_text(json.dumps(res, indent=2))
    print(split, "n =", len(y), " majority", round(res["majority"]["macro_f1"], 4))
    for t, a in res["summary"].items():
        print(f"{t}: macro-F1 {a['macro_f1']['mean']:.4f} ± {a['macro_f1']['std']:.4f} CI {np.round(a['macro_f1_ci95'], 3)} "
              f"acc {a['accuracy']['mean']:.4f} F1 {np.round(a['f1']['mean'], 3)} ens {a['ensemble']['macro_f1']:.4f}")
    print("B-A:", np.round(seeds, 4), "CI", np.round(res["b_minus_a"]["ci95"], 4))


if __name__ == "__main__":
    main()
