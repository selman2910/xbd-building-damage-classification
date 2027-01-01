"""Descriptive extras for the final report, from the saved official-test probabilities (no model is run).
-> results/final/report_extras.json

Usage: python src/report_extras.py
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd

from common import RESULTS, ROOT

FINAL = RESULTS / "final"
CFG = json.loads((FINAL / "config.json").read_text())
z = np.load(FINAL / "probs_official_test.npz")
y = pd.read_csv(ROOT / "data" / CFG["crops"] / "official_test.csv").label.to_numpy()
S = CFG["seeds"]
pred = {k: z[k].argmax(1) for k in z.files}
out = {}
for t in ("rf", "cnn_a", "cnn_b"):
    pr, rc, f1 = [], [], []
    for s in S:
        d = pred[f"{t}_seed{s}"] > 0                      # damaged = minor, major or destroyed
        tp = (d & (y > 0)).sum()
        pr.append(tp / d.sum()), rc.append(tp / (y > 0).sum()), f1.append(2 * tp / (d.sum() + (y > 0).sum()))
    out[t] = dict(binary_precision=np.mean(pr), binary_recall=np.mean(rc), binary_f1=np.mean(f1),
                  seed_pair_agreement=np.mean([(pred[f"{t}_seed{a}"] == pred[f"{t}_seed{b}"]).mean()
                                               for a, b in combinations(S, 2)]))
out["a_b_agreement"] = np.mean([(pred[f"cnn_a_seed{s}"] == pred[f"cnn_b_seed{s}"]).mean() for s in S])
(FINAL / "report_extras.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=1, default=float))
