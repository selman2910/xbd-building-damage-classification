"""One-factor-at-a-time tuning on VALIDATION only. The same setting is always applied to CNN-A and CNN-B,
and settings are ranked by the mean validation macro-F1 of the two models.

Usage: python src/tune_cnn.py base lr1e-4 ...     (finished runs are skipped)
       python src/tune_cnn.py --table
"""
import json
import subprocess
import sys
from pathlib import Path

from common import RESULTS

CONFIGS = {
    "base": [],
    "ctx": ["--crops", "crops_ctx"],
    "sqrt": ["--weighting", "sqrt"],
    "lr1e-4": ["--lr", "1e-4"],
    "ctx_sqrt": ["--crops", "crops_ctx", "--weighting", "sqrt"],
    "ctx_sqrt_ep10": ["--crops", "crops_ctx", "--weighting", "sqrt", "--epochs", "10"],
}


def table():
    lines = ["| Setting | CNN-A val macro-F1 | CNN-B val macro-F1 | Mean |", "|---|---|---|---|"]
    for c in CONFIGS:
        f = [RESULTS / "tuning" / f"{c}_{m}" / "config.json" for m in ("post", "siamese")]
        if all(x.exists() for x in f):
            v = [json.loads(x.read_text())["best_val_macro_f1"] for x in f]
            lines.append(f"| {c} | {v[0]:.4f} | {v[1]:.4f} | {sum(v) / 2:.4f} |")
    (RESULTS / "tuning" / "tuning_cnn.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    for c in [x for x in sys.argv[1:] if x != "--table"]:
        for m in ("post", "siamese"):
            out = RESULTS / "tuning" / f"{c}_{m}"
            if (out / "config.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "log.txt", "w") as log:
                subprocess.run([sys.executable, "-E", "-u", str(Path(__file__).with_name("train_cnn.py")), "--model", m,
                                "--epochs", "6", "--no-test", "--out", f"tuning/{c}_{m}", *CONFIGS[c]],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
    table()
