"""Conventional ML baseline: Random Forest on hand-crafted pre/post change features.

Features per building (computed from the 128x128 pre/post crops):
  - mean / std per RGB channel for pre, post and (post - pre)          -> 18
  - 16-bin per-channel colour histograms of pre and post + abs diff     -> 144
  - HOG (64x64 grey, 16px cells) of post and abs(HOG_post - HOG_pre)    -> 648
Also evaluates the majority-class reference baseline.

Usage: python src/train_rf.py
"""
import json
import time

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from common import RESULTS, SEED, evaluate, load_crops, load_meta

HOG = cv2.HOGDescriptor((64, 64), (32, 32), (16, 16), (16, 16), 9)


def features(pair):
    pre, post = pair[0].astype(np.float32), pair[1].astype(np.float32)
    diff = post - pre
    stats = np.concatenate([x.reshape(-1, 3).mean(0) for x in (pre, post, diff)] +
                           [x.reshape(-1, 3).std(0) for x in (pre, post, diff)])
    hists = []
    for img in (pair[0], pair[1]):
        hists.append(np.concatenate([np.histogram(img[..., c], bins=16, range=(0, 256))[0]
                                     for c in range(3)]) / (128 * 128))
    hist = np.concatenate([hists[0], hists[1], np.abs(hists[1] - hists[0])])
    hogs = [HOG.compute(cv2.resize(cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY), (64, 64))).ravel()
            for x in (pair[0], pair[1])]
    return np.concatenate([stats, hist, hogs[1], np.abs(hogs[1] - hogs[0])]).astype(np.float32)


def featurize(split):
    path = RESULTS / "rf" / f"features_{split}.npy"
    if path.exists():
        return np.load(path)
    X = load_crops(split)
    F = np.stack([features(X[i]) for i in range(len(X))])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, F)
    return F


def main():
    t = time.time()
    meta = {s: load_meta(s) for s in ["train", "val", "test"]}
    F = {s: featurize(s) for s in meta}
    print(f"features: {F['train'].shape}  ({time.time() - t:.0f}s)")
    y = {s: meta[s]["label"].to_numpy() for s in meta}

    # Majority-class reference ("no damage" for everything)
    for s in ["val", "test"]:
        evaluate("majority", s, y[s], np.zeros_like(y[s]), meta[s])

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                                min_samples_leaf=2, random_state=SEED)
    t = time.time()
    rf.fit(F["train"], y["train"])
    print(f"RF fit {time.time() - t:.0f}s")
    joblib.dump(rf, RESULTS / "rf" / "rf.joblib", compress=3)
    out = {s: evaluate("rf", s, y[s], rf.predict(F[s]), meta[s]) for s in ["val", "test"]}
    print(json.dumps({s: out[s]["macro_f1"] for s in out}))


if __name__ == "__main__":
    main()
