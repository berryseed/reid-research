"""Iteration 2: is the AP-loss predictor data-limited? Leave-one-out queries on VAL (evaluation only).

Every VAL image is a query once; its gallery is every other VAL image (same identity and same camera ignored,
Market-1501 rule; the query itself excluded). Budgets: full and lower resolutions. For the cheap budget --res we
predict "AP loss > 1 point" from label-free features of the cheap pass and train a CALM-style linear classifier
on (a) the cheap embedding + its top-10 similarity profile, (b) the profile alone, with 5 folds GROUPED BY
IDENTITY (no person in both training and evaluation folds). Reports AUROC per training-set size and the cascade
gain over the fixed-budget frontier at p = 0.1 and 0.2.

  python iter2_loo_probe.py --data ... --ckpt runs2/dsp_s0/last.pth --res 128x64 --out runs2/dsp_s0/val_loo_probe.md
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import ImageSet, ReIDViT, build_transforms, parse_market_dir
from mechanism import cache_images, embed, forward_res, gflops_res

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--split-file", default="runs2/split_seed0.json")
p.add_argument("--res", default="128x64")
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
m = ReIDViT(ck["args"]["model"], ck["num_classes"], (256, 128), pretrained=False)
m.load_state_dict({k: v for k, v in ck["model"].items() if not k.startswith("exit_")}, strict=False)
m.to(dev).eval()
sp = json.load(open(a.split_file))
tr = {os.path.basename(x[0]): x for x in parse_market_dir(os.path.join(a.data, "bounding_box_train"))}
items = [tr[n] for n in sorted(sp["val_query"] + sp["val_gallery"])]
_, tf = build_transforms((256, 128), m.vit.pretrained_cfg["mean"], m.vit.pretrained_cfg["std"])
x, pid, cam = cache_images(DataLoader(ImageSet(items, tf), batch_size=128, num_workers=0))
pid_t, cam_t = torch.as_tensor(pid), torch.as_tensor(cam)
full = embed(lambda im: m(im, "none", 1.0)[1], x, dev, 128)
RES = {"256x128": None, "224x112": (224, 112), "192x96": (192, 96), "160x80": (160, 80), "128x64": (128, 64)}
emb, cost = {}, {}
for k, hw in RES.items():
    emb[k] = full if hw is None else embed(lambda im, hw=hw: forward_res(m, im, hw), x, dev, 128)
    cost[k] = 2.930 if hw is None else gflops_res(m, hw)[0]


def per_query_ap(q):
    sim = q @ full.T
    n = len(q)
    same = pid_t[:, None] == pid_t[None]
    junk = (same & (cam_t[:, None] == cam_t[None])) | torch.eye(n, dtype=torch.bool)
    s = torch.where(junk, torch.full_like(sim, -9), sim)
    order = s.argsort(1, descending=True)
    match = (same & ~junk).gather(1, order).float()
    valid = (~junk).gather(1, order).float()
    hits = torch.cumsum(match, 1)
    rank = torch.cumsum(valid, 1)
    nm = match.sum(1)
    ap = ((hits / rank) * match).sum(1) / nm.clamp(min=1)
    top = torch.where(junk, torch.full_like(sim, -9), sim).topk(10, dim=1).values
    return ap.numpy(), (nm > 0).numpy(), top.numpy()


AP, prof = {}, {}
for k in RES:
    AP[k], ok, prof[k] = per_query_ap(emb[k])
valid = ok
fx = sorted((cost[k], AP[k][valid].mean() * 100) for k in RES)
front, best = [], -1
for g, mm in fx:
    if mm > best:
        front.append((g, mm))
        best = mm
frontier = lambda g: float(np.interp(g, [f[0] for f in front], [f[1] for f in front]))
c = a.res
loss = AP["256x128"] - AP[c]
y = (loss > 0.01)[valid]
apc, apf = AP[c][valid], AP["256x128"][valid]
P = prof[c][valid]
feat_prof = np.c_[P, P[:, :1] - P[:, 1:], P.mean(1), P.std(1)]
feat_emb = np.c_[emb[c].numpy()[valid], feat_prof]
groups = pid[valid]


def auroc(s, t):
    r = np.argsort(np.argsort(s)).astype(float)
    n1, n0 = t.sum(), (~t).sum()
    return (r[t].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)


def fit(X, t, l2):
    Xb = np.c_[X, np.ones(len(X))]
    w = np.zeros(Xb.shape[1])
    for _ in range(100):
        pr = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (pr - t) / len(t) + l2 * np.r_[w[:-1], 0]
        H = (Xb * (pr * (1 - pr))[:, None]).T @ Xb / len(t) + l2 * np.diag(np.r_[np.ones(len(w) - 1), 1e-9])
        st = np.linalg.solve(H, g)
        w -= st
        if np.abs(st).max() < 1e-7:
            break
    return w


ug = np.unique(groups)
rng = np.random.default_rng(0)
gfold = dict(zip(rng.permutation(ug), np.arange(len(ug)) % 5))
folds = np.array([gfold[g] for g in groups])
L = [f"# Leave-one-out AP-loss prediction at {c} ({os.path.basename(os.path.dirname(a.ckpt))}, VAL)", "",
     f"{valid.sum()} queries ({len(ug)} identities); {y.mean() * 100:.1f} % lose more than 1 AP point; "
     f"fixed mAP full {apf.mean() * 100:.2f}, {c} {apc.mean() * 100:.2f}.", "",
     "| features | training fraction of the other folds | AUROC (grouped 5-fold) | cascade gain p = 0.1 | p = 0.2 |",
     "| --- | --- | --- | --- | --- |"]
signals = {}
for name, X in (("top-1 similarity only", None), ("similarity profile", feat_prof), ("embedding + profile", feat_emb)):
    for frac in ((1.0,) if X is None else (0.25, 0.5, 1.0)):
        score = np.zeros(len(y))
        if X is None:
            score = -P[:, 0]
        else:
            for k in range(5):
                trn = np.flatnonzero(folds != k)
                trn = rng.choice(trn, size=int(len(trn) * frac), replace=False)
                te = folds == k
                mu, sd = X[trn].mean(0), X[trn].std(0) + 1e-6
                l2 = 1.0 if X.shape[1] > 50 else 0.01
                w = fit((X[trn] - mu) / sd, y[trn].astype(float), l2)
                score[te] = np.c_[(X[te] - mu) / sd, np.ones(te.sum())] @ w
        cells = []
        for pp in (0.1, 0.2):
            o = np.argsort(-score)[: int(round(pp * len(score)))]
            apx = apc.copy()
            apx[o] = apf[o]
            cells.append(f"{apx.mean() * 100 - frontier(cost[c] + pp * 2.930):+.2f}")
        L.append(f"| {name} | {frac} | {auroc(score, y):.3f} | {cells[0]} | {cells[1]} |")
o = np.argsort(-loss[valid])[: int(round(0.1 * len(y)))]
apx = apc.copy()
apx[o] = apf[o]
L += ["", f"Oracle cascade gain at p = 0.1: {apx.mean() * 100 - frontier(cost[c] + 0.293):+.2f}",
      "l2 = 1.0 for embedding features, 0.01 for profile features (fixed in advance, not tuned)."]
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
