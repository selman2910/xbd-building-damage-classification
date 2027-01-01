"""ANN-1 (CNN-A, post-only) and ANN-2 (CNN-B, Siamese pre+post) training.

Both use an ImageNet-pretrained ResNet-18 backbone, the same head
(Dense(256, ReLU) -> Dropout(0.3) -> 4 logits), weighted cross-entropy (weights from
the training split), AdamW, batch 64, early stopping on validation macro-F1.
The best-on-validation checkpoint is evaluated once on the test split.

Usage:
  python src/train_cnn.py --model post     # CNN-A
  python src/train_cnn.py --model siamese  # CNN-B
Tuning / final runs (never touch test):
  python src/train_cnn.py --model post --out tuning/x --train-frac 0.4 --epochs 5 --no-test
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from common import CROPS, RESULTS, SEED, class_weights, evaluate, load_meta

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1) * 255
REC = 2 * 128 * 128 * 3


class PairDataset(Dataset):
    """Returns uint8 tensor (2, 3, H, W) [pre, post]; augmentation is identical for both images."""

    def __init__(self, split, augment, crops="crops", tile_frac=1.0):
        self.path = CROPS.parent / crops / f"{split}.npy"
        meta = load_meta(split)
        self.y = meta["label"].to_numpy()
        self.idx = np.arange(len(self.y))
        if tile_frac < 1:  # random subset of TILES, stratified by disaster (used for tuning only)
            t = meta.groupby("tile")["disaster"].first().reset_index()
            keep = t.groupby("disaster").sample(frac=tile_frac, random_state=SEED).tile
            self.idx = np.where(meta.tile.isin(keep))[0]
            self.y = self.y[self.idx]
        self.augment = augment
        self.mm = None  # opened lazily inside each worker

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if self.mm is None:              # plain seek+read: far faster than memmap page faults on Windows
            self.offset = np.load(self.path, mmap_mode="r").offset
            self.mm = open(self.path, "rb", buffering=0)
        self.mm.seek(self.offset + int(self.idx[i]) * REC)
        x = np.frombuffer(self.mm.read(REC), np.uint8).reshape(2, 128, 128, 3)                      # (2, H, W, 3)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            x = np.rot90(x, np.random.randint(4), axes=(1, 2))
        x = torch.from_numpy(np.array(x, order="C")).permute(0, 3, 1, 2)
        return x, int(self.y[i])


def backbone():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()                                 # -> 512-d after global average pooling
    return m


def head(in_dim):
    return nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, 4))


class PostOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.cls = backbone(), head(512)

    def forward(self, x):                               # x: (B, 2, 3, H, W)
        return self.cls(self.enc(x[:, 1].contiguous(memory_format=torch.channels_last)))


class Siamese(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.cls = backbone(), head(512 * 3)  # shared weights for both branches

    def forward(self, x):
        B = x.shape[0]
        f = self.enc(x.flatten(0, 1).contiguous(memory_format=torch.channels_last)).view(B, 2, -1)
        pre, post = f[:, 0], f[:, 1]
        return self.cls(torch.cat([pre, post, (post - pre).abs()], 1))


def predict(model, loader, dev, probs=False):
    model.eval()
    preds, ys, loss_sum = [], [], 0.0
    ce = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y in loader:
            x = (x.to(dev, non_blocking=True).float() - MEAN.to(dev)) / STD.to(dev)
            y = y.to(dev)
            out = model(x)
            loss_sum += ce(out.float(), y).item()
            preds.append(out.float().softmax(1).cpu() if probs else out.argmax(1).cpu())
            ys.append(y.cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(preds).numpy()
    return y, p, loss_sum / len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["post", "siamese"], required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-minutes", type=float, default=1e9, help="stop starting new epochs after this")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--weighting", choices=["balanced", "sqrt"], default="balanced",
                    help="class weights 1/n_k or 1/sqrt(n_k), from training labels")
    ap.add_argument("--crops", default="crops", help="crop set under data/")
    ap.add_argument("--train-frac", type=float, default=1.0, help="fraction of training tiles")
    ap.add_argument("--out", default=None, help="output folder under results/")
    ap.add_argument("--no-test", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    name = a.out or ("cnn_a_post" if a.model == "post" else "cnn_b_siamese")
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)

    tr = PairDataset("train", True, a.crops, a.train_frac)
    kw = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=True, persistent_workers=True)
    dl_tr = DataLoader(tr, shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(PairDataset("val", False, a.crops), shuffle=False, **{**kw, "batch_size": 256})

    model = (PostOnly() if a.model == "post" else Siamese()).to(dev).to(memory_format=torch.channels_last)
    w = class_weights(tr.y)
    if a.weighting == "sqrt":
        w = np.sqrt(w)
    w = torch.tensor(w, dtype=torch.float32, device=dev)
    print("class weights (train):", w.cpu().numpy().round(3))
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(dl_tr))

    hist, best, bad, t0 = [], -1.0, 0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        te, tl, n = time.time(), torch.zeros((), device=dev), 0
        for x, y in dl_tr:
            x = (x.to(dev, non_blocking=True).float() - MEAN.to(dev)) / STD.to(dev)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.detach() * len(y)
            n += len(y)
        tl = tl.item()
        yv, pv, vl = predict(model, dl_va, dev)
        f1 = f1_score(yv, pv, labels=range(4), average="macro", zero_division=0)
        hist.append(dict(epoch=ep, train_loss=tl / n, val_loss=vl, val_macro_f1=f1, sec=time.time() - te))
        print(f"ep {ep}: train_loss={tl / n:.4f} val_loss={vl:.4f} val_macroF1={f1:.4f} ({time.time() - te:.0f}s)",
              flush=True)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        if f1 > best:
            best, bad = f1, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time budget reached")
            break

    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h.epoch, h.train_loss, "o-", label="train")
    ax[0].plot(h.epoch, h.val_loss, "o-", label="val")
    ax[0].set(xlabel="epoch", ylabel="weighted CE loss", title=f"{name} loss")
    ax[0].legend()
    ax[1].plot(h.epoch, h.val_macro_f1, "o-")
    ax[1].set(xlabel="epoch", ylabel="macro-F1", title="validation macro-F1")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    for split in ["val"] if a.no_test else ["val", "test"]:
        dl = dl_va if split == "val" else DataLoader(PairDataset("test", False, a.crops), shuffle=False,
                                                     **{**kw, "batch_size": 256})
        y, p, _ = predict(model, dl, dev)
        evaluate(name, split, y, p, load_meta(split))
    (out / "config.json").write_text(json.dumps({**vars(a), "best_val_macro_f1": best,
                                                 "epochs_run": len(hist)}, indent=2))


if __name__ == "__main__":
    main()
