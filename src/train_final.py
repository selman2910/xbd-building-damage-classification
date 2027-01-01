"""Final training: 3 seeds per model with the settings selected on validation (results/final/config.json).
No test data is read here. Finished runs are skipped.

Usage: python src/train_final.py cnn | rf
"""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from common import RESULTS, ROOT, load_meta

FINAL = RESULTS / "final"
CFG = json.loads((FINAL / "config.json").read_text())


def cnn():
    for seed in CFG["seeds"]:
        for m, tag in (("post", "cnn_a"), ("siamese", "cnn_b")):
            out = FINAL / f"{tag}_seed{seed}"
            if (out / "config.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "log.txt", "w") as log:
                subprocess.run([sys.executable, "-E", "-u", str(Path(__file__).with_name("train_cnn.py")), "--model", m,
                                "--no-test", "--seed", str(seed), "--out", f"final/{out.name}", *CFG["cnn_args"]],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            print(out.name, "done", flush=True)


def rf():
    c = CFG["rf"]
    X, y = np.load(ROOT / "data" / CFG["crops"] / "rf_train.npy"), load_meta("train").label.to_numpy()
    for seed in CFG["seeds"]:
        idx = np.arange(len(y))
        if c["undersample"]:
            rng = np.random.default_rng(seed)
            maj = rng.choice(np.where(y == 0)[0], 3 * np.bincount(y)[1:].max(), replace=False)
            idx = np.sort(np.concatenate([maj, np.where(y > 0)[0]]))
        m = RandomForestClassifier(300, class_weight="balanced", min_samples_leaf=c["leaf"],
                                   max_features=c["max_features"], n_jobs=6, random_state=seed)
        m.fit(X[idx], y[idx])
        out = FINAL / f"rf_seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(m, out / "rf.joblib", compress=3)
        print(out.name, "done", flush=True)


if __name__ == "__main__":
    {"cnn": cnn, "rf": rf}[sys.argv[1]]()
