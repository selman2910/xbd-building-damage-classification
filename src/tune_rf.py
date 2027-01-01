"""RF tuning on VALIDATION only (100 trees per setting; the final model uses 300, as in the proposal).

With near-pure leaves, class_weight="balanced" hardly changes RF votes, so the preliminary RF
collapsed to "no damage". Larger leaves / undersampling the majority class are compared here.
Usage: python src/tune_rf.py
"""
import json
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from common import RESULTS, SEED, load_meta


def main():
    X, V = (np.load(RESULTS / "rf" / f"features_{s}.npy") for s in ("train", "val"))
    y, yv = (load_meta(s).label.to_numpy() for s in ("train", "val"))
    rng = np.random.default_rng(SEED)
    maj = rng.choice(np.where(y == 0)[0], 3 * np.bincount(y)[1:].max(), replace=False)
    under = np.sort(np.concatenate([maj, np.where(y > 0)[0]]))
    out = []
    for leaf in (2, 10, 30, 80):
        for mf in ("sqrt", 0.1):
            for name, idx in (("all", None), ("undersample", under)):
                t = time.time()
                rf = RandomForestClassifier(100, class_weight="balanced", min_samples_leaf=leaf, max_features=mf,
                                            n_jobs=6, random_state=SEED)
                rf.fit(X if idx is None else X[idx], y if idx is None else y[idx])
                p = rf.predict(V)
                out.append(dict(leaf=leaf, max_features=mf, data=name,
                                val_macro_f1=float(f1_score(yv, p, average="macro"))))
                print(out[-1], f"{time.time() - t:.0f}s", flush=True)
    (RESULTS / "tuning").mkdir(exist_ok=True)
    (RESULTS / "tuning" / "tuning_rf.json").write_text(json.dumps(out, indent=2))
    print("best", max(out, key=lambda r: r["val_macro_f1"]))


if __name__ == "__main__":
    main()
