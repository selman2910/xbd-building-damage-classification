"""Re-evaluate all saved models on val/test with identical metrics and write results/summary.md.

Usage: python src/evaluate_all.py
"""
import json

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import CLASSES, RESULTS, evaluate, load_meta
from train_cnn import PairDataset, PostOnly, Siamese, predict


def main():
    meta = {s: load_meta(s) for s in ["val", "test"]}
    y = {s: meta[s]["label"].to_numpy() for s in meta}
    res = {}
    for s in meta:
        res[("majority", s)] = evaluate("majority", s, y[s], np.zeros_like(y[s]), meta[s])
    rf = joblib.load(RESULTS / "rf" / "rf.joblib")
    for s in meta:
        res[("rf", s)] = evaluate("rf", s, y[s], rf.predict(np.load(RESULTS / "rf" / f"features_{s}.npy")), meta[s])
    for name, cls in [("cnn_a_post", PostOnly), ("cnn_b_siamese", Siamese)]:
        ckpt = RESULTS / name / "best.pt"
        if not ckpt.exists():
            continue
        model = cls().cuda()
        model.load_state_dict(torch.load(ckpt, map_location="cuda"))
        for s in meta:
            dl = DataLoader(PairDataset(s, augment=False), batch_size=256, num_workers=4)
            yt, p, _ = predict(model, dl, "cuda")
            res[(name, s)] = evaluate(name, s, yt, p, meta[s])

    lines = ["| Model | Split | Macro-F1 | Accuracy | " + " | ".join(f"Recall {c}" for c in CLASSES) + " |",
             "|---" * (4 + len(CLASSES)) + "|"]
    for (m, s), r in res.items():
        rec = " | ".join(f"{r['per_class'][c]['recall']:.3f}" for c in CLASSES)
        lines.append(f"| {m} | {s} | {r['macro_f1']:.4f} | {r['accuracy']:.4f} | {rec} |")
    lines += ["", "Per-disaster macro-F1 (test; macro over classes present in that disaster)", "",
              "| Disaster | n | " + " | ".join(m for m in dict.fromkeys(k[0] for k in res)) + " |",
              "|---" * (2 + len(dict.fromkeys(k[0] for k in res))) + "|"]
    models = list(dict.fromkeys(k[0] for k in res))
    for d, v in res[("rf", "test")]["per_disaster"].items():
        lines.append(f"| {d} | {v['n']} | " +
                     " | ".join(f"{res[(m, 'test')]['per_disaster'][d]['macro_f1']:.3f}" for m in models) + " |")
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
