"""Iteration 3 mechanism diagnostic (ITER3_PLAN.md Section 3): discrimination versus compatibility.

For each checkpoint, queries AND gallery of the Market-1501 test split are embedded at four budgets
(full 256x128, 192x96, 128x64, ToMe-style merging r = 11). The mAP of every (query budget, gallery budget) pair
is computed with the standard protocol (same identity and camera ignored):
  diagonal      = symmetric retrieval (both sides at one budget: no compatibility needed);
  full column   = asymmetric retrieval against the full-cost gallery (what deployment uses).
"Compatibility gap" at budget b = mAP(b -> b) - mAP(b -> full): positive means the cheap embedding works better
with its own kind than with the full gallery, i.e. the two embeddings are not interchangeable.
Effective rank (participation ratio of the gallery embedding's covariance eigenvalues) is reported per budget.

Images are streamed once and every batch is embedded at all budgets (low RAM; safe next to a training run).
  python iter3_decomp.py --data ... --ckpts runs/sp_mixed_s0/last.pth ... --out runs3/decomp_test.json
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import ImageSet, ReIDViT, build_transforms, evaluate_rank, parse_market_dir

BUDGETS = (("256x128", "none", None, 0), ("192x96", "none", (192, 96), 0), ("128x64", "none", (128, 64), 0),
           ("m11", "merge_r", None, 11))

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--ckpts", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--batch", type=int, default=256)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
q_items = parse_market_dir(os.path.join(a.data, "query"))
g_items = parse_market_dir(os.path.join(a.data, "bounding_box_test"))


@torch.no_grad()
def embed_all(model, items, tf):
    out = {b[0]: [] for b in BUDGETS}
    pids, cams = [], []
    for x, pid, cam in DataLoader(ImageSet(items, tf), batch_size=a.batch, shuffle=False, num_workers=0):
        x = x.to(dev)
        for name, mode, hw, r in BUDGETS:
            model.tome_r = r
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                bn = model(x, mode, 1.0, hw)[1]
            out[name].append(F.normalize(bn.float(), dim=1).cpu())
        model.tome_r = 0
        pids.append(pid.numpy())
        cams.append(cam.numpy())
    return {k: torch.cat(v) for k, v in out.items()}, np.concatenate(pids), np.concatenate(cams)


def eff_rank(e):
    c = torch.cov(e.T.double())
    ev = torch.linalg.eigvalsh(c).clamp(min=0)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


res = {}
for ck_path in a.ckpts:
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    model = ReIDViT(ck["args"]["model"], ck["num_classes"], (256, 128), pretrained=False)
    model.load_state_dict({k: v for k, v in ck["model"].items() if not k.startswith("exit_")}, strict=False)
    model.to(dev).eval()
    cfg = model.vit.pretrained_cfg
    _, tf = build_transforms((256, 128), cfg.get("mean", (0.5,) * 3), cfg.get("std", (0.5,) * 3))
    Q, qp, qc = embed_all(model, q_items, tf)
    G, gp, gc = embed_all(model, g_items, tf)
    m = {f"{qb}->{gb}": evaluate_rank(Q[qb], G[gb], qp, gp, qc, gc, dev)[0] for qb in Q for gb in G}
    r = {b: eff_rank(G[b]) for b in G}
    name = os.path.basename(os.path.dirname(ck_path))
    res[name] = {"map": m, "eff_rank": r}
    print(name, " ".join(f"{b}: sym {m[f'{b}->{b}']:.2f} asym {m[f'{b}->256x128']:.2f}" for b in G), flush=True)
    del model
    torch.cuda.empty_cache()
json.dump(res, open(a.out, "w"), indent=1)
print("saved", a.out)
