"""Iteration 2: do label-free per-query signals of the cheap pass predict its AP loss? (VAL, evaluation only)

Signals of a cheap query (resolution --res, full depth), none of which needs the full-cost pass:
  bn_norm   : L2 norm of the BNNeck output before normalisation (quality indicator, cf. MagFace / AdaFace)
  feat_norm : L2 norm of the pre-BNNeck class-token feature
  flip_cos  : cos between the cheap embeddings of the image and its horizontal flip (costs a second cheap pass)
  top1_sim  : highest gallery similarity (E17 signal), for reference
Target: AP_full - AP_cheap > 1 point (labels of held-out identities). Reports AUROC and the two-stage cascade
(escalate the fraction p with the highest risk) against the fixed-budget frontier of the same model.

  python iter2_signals.py --data ... --ckpt runs2/dsp_s0/last.pth --stats runs2/dsp_s0/val_stats.npz --out runs2/dsp_s0/val_signals.md
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import ImageSet, ReIDViT, build_transforms, parse_market_dir
from mechanism import cache_images

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--stats", required=True)
p.add_argument("--split-file", default="runs2/split_seed0.json")
p.add_argument("--res", default="128x64")
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
hw = tuple(int(v) for v in a.res.split("x"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
m = ReIDViT(ck["args"]["model"], ck["num_classes"], (256, 128), pretrained=False)
m.load_state_dict({k: v for k, v in ck["model"].items() if not k.startswith("exit_")}, strict=False)
m.to(dev).eval()
sp = json.load(open(a.split_file))
tr = {os.path.basename(x[0]): x for x in parse_market_dir(os.path.join(a.data, "bounding_box_train"))}
_, tf = build_transforms((256, 128), m.vit.pretrained_cfg["mean"], m.vit.pretrained_cfg["std"])
qx, qp, _ = cache_images(DataLoader(ImageSet([tr[n] for n in sp["val_query"]], tf), batch_size=128, num_workers=0))
feat, bn, bnf = [], [], []
with torch.no_grad():
    for s in range(0, len(qx), 128):
        x = qx[s:s + 128].to(dev).float()
        f1, b1, _ = m(x, "none", 1.0, hw)
        _, b2, _ = m(torch.flip(x, dims=[3]), "none", 1.0, hw)
        feat.append(f1.cpu()), bn.append(b1.cpu()), bnf.append(b2.cpu())
feat, bn, bnf = torch.cat(feat), torch.cat(bn), torch.cat(bnf)
z = np.load(a.stats)
cheap, full = f"{a.res}_d12", "256x128_d12"
valid = ~np.isnan(z[full + "/ap"])
loss = np.nan_to_num(z[full + "/ap"] - z[cheap + "/ap"])
y = loss > 0.01
sig = {"bn_norm (low = risky)": -bn.norm(dim=1).numpy(), "feat_norm (low = risky)": -feat.norm(dim=1).numpy(),
       "flip_cos (low = risky)": -F.cosine_similarity(bn, bnf, dim=1).numpy(),
       "top1_sim (low = risky)": -z[cheap + "/top10_sim"][:, 0], "oracle": loss}


def auroc(s, t):
    r = np.argsort(np.argsort(s)).astype(float)
    n1, n0 = t.sum(), (~t).sum()
    return (r[t].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)


names = [str(n) for n in z["budgets"]]
fx = sorted((float(z[n + "/gflops"]), float(np.nanmean(z[n + "/ap"][valid]) * 100)) for n in names if n.endswith("_d12"))
front, best = [], -1
for g, mm in fx:
    if mm > best:
        front.append((g, mm))
        best = mm
frontier = lambda g: float(np.interp(g, [f[0] for f in front], [f[1] for f in front]))
gc, gf = float(z[cheap + "/gflops"]), float(z[full + "/gflops"])
L = [f"# Label-free signals of AP loss at {a.res} ({os.path.basename(os.path.dirname(a.ckpt))}, VAL)", "",
     f"{valid.sum()} queries; {y[valid].mean() * 100:.1f} % lose more than 1 AP point at {a.res}.", "",
     "| signal | AUROC (AP loss > 1) | cascade p = 0.1: GFLOPs / mAP / gain vs frontier | p = 0.2 |", "| --- | --- | --- | --- |"]
for k, s in sig.items():
    cells = []
    for pp in (0.1, 0.2):
        order = np.argsort(-s[valid])[: int(round(pp * valid.sum()))]
        apx = z[cheap + "/ap"][valid].copy()
        apx[order] = z[full + "/ap"][valid][order]
        g = gc + pp * gf + (gc if k.startswith("flip") else 0)
        cells.append(f"{g:.3f} / {np.mean(apx) * 100:.2f} / {np.mean(apx) * 100 - frontier(g):+.2f}")
    L.append(f"| {k} | {auroc(s[valid], y[valid]):.3f} | {cells[0]} | {cells[1]} |")
# CALM-style learned exit classifier on the hidden state: L2-regularised logistic regression on the 384-d
# cheap embedding (+ its similarity profile), 5-fold cross-fitted, regularisation chosen by inner CV on each train fold
X = np.c_[F.normalize(bn, dim=1).numpy(), z[cheap + "/top10_sim"]][valid]
yy = y[valid].astype(float)


def fit(Xt, yt, l2):
    w = np.zeros(Xt.shape[1] + 1)
    Xb = np.c_[Xt, np.ones(len(Xt))]
    for _ in range(100):
        pr = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (pr - yt) / len(yt) + l2 * np.r_[w[:-1], 0]
        H = (Xb * (pr * (1 - pr))[:, None]).T @ Xb / len(yt) + l2 * np.diag(np.r_[np.ones(len(w) - 1), 1e-9])
        st = np.linalg.solve(H, g)
        w -= st
        if np.abs(st).max() < 1e-7:
            break
    return w


def pred(w, Xt):
    return np.c_[Xt, np.ones(len(Xt))] @ w


folds = np.random.default_rng(0).permutation(len(yy)) % 5
score = np.zeros(len(yy))
for k in range(5):
    tr_, te_ = folds != k, folds == k
    mu, sd = X[tr_].mean(0), X[tr_].std(0) + 1e-6
    Xs = (X - mu) / sd
    best_l2, best_au = None, -1
    for l2 in (1e-2, 1e-1, 1.0, 10.0):          # inner 4-fold CV on the training folds only
        inner = np.flatnonzero(tr_)
        sub = np.zeros(len(inner))
        f2 = np.arange(len(inner)) % 4
        for j in range(4):
            w = fit(Xs[inner[f2 != j]], yy[inner[f2 != j]], l2)
            sub[f2 == j] = pred(w, Xs[inner[f2 == j]])
        au_ = auroc(sub, yy[inner].astype(bool))
        if au_ > best_au:
            best_l2, best_au = l2, au_
    score[te_] = pred(fit(Xs[tr_], yy[tr_], best_l2), Xs[te_])
order = np.argsort(-score)
cells = []
for pp in (0.1, 0.2):
    o = order[: int(round(pp * len(order)))]
    apx = z[cheap + "/ap"][valid].copy()
    apx[o] = z[full + "/ap"][valid][o]
    g = gc + pp * gf
    cells.append(f"{g:.3f} / {np.mean(apx) * 100:.2f} / {np.mean(apx) * 100 - frontier(g):+.2f}")
L.append(f"| learned linear probe on the cheap embedding (5-fold cross-fitted) | {auroc(score, yy.astype(bool)):.3f} | "
         f"{cells[0]} | {cells[1]} |")
L += ["", "flip_cos needs a second cheap pass; its cost is included."]
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
