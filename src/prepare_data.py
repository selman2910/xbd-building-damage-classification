"""Step 1: tile-level split + per-building pre/post crops.

Reads xBD train labels, splits *tiles* 70/15/15 (stratified by disaster, fixed seed),
crops each building from the pre- and post-disaster images with a context margin,
resizes to 128x128 and stores everything in one uint8 memmap per split:
    data/crops/{split}.npy   shape (N, 2, 128, 128, 3)   [:,0]=pre, [:,1]=post
    data/crops/{split}.csv   one row per building (tile, disaster, label, area, ...)

Usage: python src/prepare_data.py
       python src/prepare_data.py --out crops_ctx --margin 0.75 --min-side 48   # wider context
       python src/prepare_data.py --official-test DIR --out crops_ctx ...       # final held-out set
"""
import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "train"
OUT = ROOT / "data" / "crops"
SEED = 42
CROP = 128
MARGIN = 0.25          # context added on each side, relative to bbox size
MIN_AREA = 50.0        # px^2; smaller polygons are dropped (~1.4% of buildings)
MIN_SIDE = 24          # minimum crop side in px before resizing
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
LABEL = {c: i for i, c in enumerate(CLASSES)}
NUM_RE = re.compile(r"(-?[\d.]+) (-?[\d.]+)")


def parse_polygon(wkt):
    pts = np.array([[float(a), float(b)] for a, b in NUM_RE.findall(wkt)])
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return x.min(), y.min(), x.max(), y.max(), area


def collect_buildings(raw=RAW):
    rows = []
    for f in sorted((raw / "labels").glob("*_post_disaster.json")):
        tile = f.name.replace("_post_disaster.json", "")
        j = json.loads(f.read_text(encoding="utf8"))
        disaster = j["metadata"]["disaster"]
        for b in j["features"]["xy"]:
            sub = b["properties"].get("subtype")
            if sub not in LABEL:          # drops "un-classified"
                continue
            x0, y0, x1, y1, area = parse_polygon(b["wkt"])
            if area < MIN_AREA:
                continue
            rows.append(dict(tile=tile, disaster=disaster, label=LABEL[sub],
                             uid=b["properties"]["uid"], area=area,
                             x0=x0, y0=y0, x1=x1, y1=y1))
    return pd.DataFrame(rows)


def split_tiles(df):
    tiles = df.groupby("tile")["disaster"].first().reset_index()
    tr, rest = train_test_split(tiles, test_size=0.30, stratify=tiles["disaster"], random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest["disaster"], random_state=SEED)
    m = {**{t: "train" for t in tr.tile}, **{t: "val" for t in va.tile}, **{t: "test" for t in te.tile}}
    df["split"] = df["tile"].map(m)
    return df


def square_box(r, margin=MARGIN, min_side=MIN_SIDE):
    cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
    side = max(r.x1 - r.x0, r.y1 - r.y0) * (1 + 2 * margin)
    side = max(side, min_side)
    h = side / 2
    return int(round(cx - h)), int(round(cy - h)), int(round(cx + h)), int(round(cy + h))


def crop(img, box):
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    c = img[y0:y1, x0:x1]
    return cv2.resize(c, (CROP, CROP), interpolation=cv2.INTER_AREA)


def work(args):
    path, raw, tile, idx, boxes = args
    mm = np.load(path, mmap_mode="r+")
    for k, phase in enumerate(["pre", "post"]):
        # np.fromfile + imdecode: cv2.imread fails on non-ASCII Windows paths
        img = cv2.imdecode(np.fromfile(raw / "images" / f"{tile}_{phase}_disaster.png", dtype=np.uint8),
                           cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for i, box in zip(idx, boxes):
            mm[i, k] = crop(img, box)
    mm.flush()
    del mm
    return len(idx)


def write_split(d, split, out, raw, margin, min_side):
    d = d.reset_index(drop=True)
    d.to_csv(out / f"{split}.csv", index_label="idx")
    path = out / f"{split}.npy"
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(d), 2, CROP, CROP, 3))
    del mm
    jobs = [(path, raw, tile, g.index.to_numpy(), [square_box(r, margin, min_side) for r in g.itertuples()])
            for tile, g in d.groupby("tile")]
    with Pool(8) as pool:
        done = sum(pool.imap_unordered(work, jobs, chunksize=4))
    print(f"{split}: {done} buildings from {len(jobs)} tiles", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="crops")
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--min-side", type=int, default=MIN_SIDE)
    ap.add_argument("--official-test", default=None, help="folder with images/ and labels/ of the test archive")
    a = ap.parse_args()
    out = ROOT / "data" / a.out
    out.mkdir(parents=True, exist_ok=True)
    if a.official_test:
        raw = Path(a.official_test).resolve()
        write_split(collect_buildings(raw), "official_test", out, raw, a.margin, a.min_side)
        return
    df = split_tiles(collect_buildings())
    print(df.groupby(["split", "label"]).size().unstack())
    for split in ["train", "val", "test"]:
        write_split(df[df.split == split], split, out, RAW, a.margin, a.min_side)


if __name__ == "__main__":
    main()
