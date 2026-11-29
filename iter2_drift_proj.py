"""Iteration 2 diagnostic: how much of a cheap query's drift changes its similarities to the gallery?

For each query: d = ||e_c - e_f|| (drift; the Cauchy-Schwarz bound says no similarity moves by more than d),
dS_g = (e_c - e_f) . g for every gallery image g (actual similarity change),
rank-relevant change = mean dS over the query's true matches minus mean dS over its 10 hardest impostors
(under the full query). Reports median |dS| / d and |rank-relevant change| / d. Labels are used: VAL only.

  python iter2_drift_proj.py --data ... --ckpts runs2/dbase_s0/last.pth runs2/dsp_s0/last.pth --res 128x64 --out runs2/drift_proj_val.md
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import ImageSet, ReIDViT, build_transforms, parse_market_dir
from mechanism import cache_images, embed, forward_res

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--ckpts", nargs="+", required=True)
p.add_argument("--split-file", default="runs2/split_seed0.json")
p.add_argument("--res", default="128x64")
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
hw = tuple(int(v) for v in a.res.split("x"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sp = json.load(open(a.split_file))
tr = {os.path.basename(x[0]): x for x in parse_market_dir(os.path.join(a.data, "bounding_box_train"))}
qi, gi = [tr[n] for n in sp["val_query"]], [tr[n] for n in sp["val_gallery"]]
lines = [f"# Projected drift at {a.res} (VAL)", "",
         "| model | median drift d | median max_g abs(dS_g) / d | median abs(rank-relevant dS) / d | "
         "mean rank-relevant dS (negative = matches lose ground) |", "| --- | --- | --- | --- | --- |"]
cached = None
for path in a.ckpts:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    ex = [int(s) for s in str(ck["args"].get("exits", "") or "").split(",") if s.strip()]
    m = ReIDViT(ck["args"]["model"], ck["num_classes"], (256, 128), pretrained=False, exits=ex)
    m.load_state_dict(ck["model"])
    m.to(dev).eval()
    if cached is None:
        _, tf = build_transforms((256, 128), m.vit.pretrained_cfg["mean"], m.vit.pretrained_cfg["std"])
        cached = [cache_images(DataLoader(ImageSet(it, tf), batch_size=128, num_workers=0)) for it in (qi, gi)]
    (qx, qp, qc), (gx, gp, gc) = cached
    full = lambda im: m(im, "none", 1.0)[1]
    g = embed(full, gx, dev, 128)
    ef = embed(full, qx, dev, 128)
    ec = embed(lambda im: forward_res(m, im, hw), qx, dev, 128)
    d = (ec - ef).norm(dim=1)
    dS = (ec - ef) @ g.T                                  # actual change of every similarity
    sf = ef @ g.T
    same = torch.as_tensor(gp)[None] == torch.as_tensor(qp)[:, None]
    junk = same & (torch.as_tensor(gc)[None] == torch.as_tensor(qc)[:, None])
    pos = same & ~junk
    neg_s = torch.where(same, torch.full_like(sf, -9), sf)
    hard = torch.zeros_like(same)
    hard.scatter_(1, neg_s.topk(10, dim=1).indices, True)
    ok = pos.any(1)
    rel = (dS * pos).sum(1) / pos.sum(1).clamp(min=1) - (dS * hard).sum(1) / 10
    r_max = (dS.abs().max(1).values / d)[ok]
    r_rel = (rel.abs() / d)[ok]
    lines.append(f"| {os.path.basename(os.path.dirname(path))} | {d[ok].median():.3f} | {r_max.median():.3f} | "
                 f"{r_rel.median():.3f} | {rel[ok].mean():+.4f} |")
    print(lines[-1], flush=True)
open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("saved", a.out)
