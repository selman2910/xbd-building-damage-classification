"""RF with the selected setting on both crop sets (validation only)."""
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from common import RESULTS, ROOT, SEED, load_meta

y, yv = (load_meta(s).label.to_numpy() for s in ("train", "val"))
out = {}
for name, d in (("crops", None), ("crops_ctx", ROOT / "data" / "crops_ctx")):
    X, V = (np.load(RESULTS / "rf" / f"features_{s}.npy" if d is None else d / f"rf_{s}.npy") for s in ("train", "val"))
    rf = RandomForestClassifier(100, class_weight="balanced", min_samples_leaf=30, max_features=0.1, n_jobs=6,
                                random_state=SEED).fit(X, y)
    out[name] = float(f1_score(yv, rf.predict(V), average="macro"))
    print(name, out[name], flush=True)
(RESULTS / "tuning" / "tuning_rf_ctx.json").write_text(json.dumps(out, indent=2))
