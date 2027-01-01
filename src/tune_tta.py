"""Does flip/rotation test-time augmentation help? Validation only. Usage: python src/tune_tta.py <config>"""
import json
import sys

import torch
from sklearn.metrics import f1_score

from common import RESULTS, ROOT, load_meta
from final_eval import cnn_probs
from train_cnn import PostOnly, Siamese

if __name__ == "__main__":
    c, nets = sys.argv[1], {}
    for m, cls in (("post", PostOnly), ("siamese", Siamese)):
        nets[m] = cls().cuda().eval()
        nets[m].load_state_dict(torch.load(RESULTS / "tuning" / f"{c}_{m}" / "best.pt", weights_only=True))
    y, out = load_meta("val").label.to_numpy(), {}
    for tta in (False, True):
        P = cnn_probs(nets, ROOT / "data" / "crops_ctx" / "val.npy", tta)
        out[f"tta={tta}"] = {m: float(f1_score(y, p.argmax(1), average="macro")) for m, p in P.items()}
    (RESULTS / "tuning" / "tuning_tta.json").write_text(json.dumps(out, indent=2))
    print(out)
