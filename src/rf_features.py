"""Parallel RF feature extraction for any crop set / split -> data/<crops>/rf_<split>.npy

Usage: python src/rf_features.py crops_ctx train val test
"""
import sys

import numpy as np
from joblib import Parallel, delayed

from common import ROOT


def chunk(path, a, b):
    from train_rf import features
    X = np.load(path, mmap_mode="r")
    return np.stack([features(X[i]) for i in range(a, b)])


def main():
    crops = sys.argv[1]
    for split in sys.argv[2:]:
        path = ROOT / "data" / crops / f"{split}.npy"
        n = len(np.load(path, mmap_mode="r"))
        edges = list(range(0, n, 1000)) + [n]
        F = np.concatenate(Parallel(6)(delayed(chunk)(path, a, b) for a, b in zip(edges, edges[1:])))
        np.save(ROOT / "data" / crops / f"rf_{split}.npy", F)
        print(crops, split, F.shape, flush=True)


if __name__ == "__main__":
    main()
