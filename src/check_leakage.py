"""Geographic leakage check: does the same physical building appear in more than one partition?

xBD tiles are cut from larger scenes and can overlap. Uses the lng_lat polygons of the labels.
Usage: python src/check_leakage.py [dir_with_official_test_labels]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from common import CROPS, RESULTS, ROOT

NUM = re.compile(r"(-?[\d.]+) (-?[\d.]+)")
R_EARTH = 6371000.0


def centroids(label_dir):
    rows = []
    for f in sorted(Path(label_dir).glob("*_post_disaster.json")):
        j = json.loads(f.read_text(encoding="utf8"))
        for b in j["features"]["lng_lat"]:
            p = np.array(NUM.findall(b["wkt"]), dtype=float)
            c = (p.min(0) + p.max(0)) / 2
            rows.append((b["properties"]["uid"], f.name.replace("_post_disaster.json", ""), c[0], c[1]))
    return pd.DataFrame(rows, columns=["uid", "tile", "lng", "lat"])


def main():
    geo = centroids(ROOT / "data" / "raw" / "train" / "labels")
    parts = {}
    for s in ["train", "val", "test"]:
        m = pd.read_csv(CROPS / f"{s}.csv")
        parts[s] = m.merge(geo.drop(columns="tile"), on="uid", how="left")
        assert len(parts[s]) == len(m) and parts[s].lng.notna().all()
    if len(sys.argv) > 1:
        parts["official_test"] = centroids(sys.argv[1])
    tree = BallTree(np.radians(parts["train"][["lat", "lng"]]), metric="haversine")
    out = {}
    for s in [k for k in parts if k != "train"]:
        d = tree.query(np.radians(parts[s][["lat", "lng"]]), k=1)[0][:, 0] * R_EARTH
        out[s] = dict(n=len(d), **{f"within_{r}m_of_a_train_building": float((d < r).mean()) for r in [1, 2, 3, 5]},
                      median_m=float(np.median(d)))
        print(s, out[s])
        if s != "official_test":
            t = parts[s].assign(dup=d < 2).groupby("disaster").dup.mean()
            print(t.round(4).to_string())
    (RESULTS / "leakage_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
