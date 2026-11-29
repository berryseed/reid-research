"""Iteration 2: per-query statistics for every query budget of one checkpoint (evaluation only).

Gallery: always the final-layer, full-resolution embedding of the same model (the deployed full-cost gallery).
Query budgets b = (input resolution, exit block): resolutions {256x128, 224x112, 192x96, 160x80, 128x64} x exits
{model.exits..., 12 = final}, plus gradual merging r = 11 at full depth. Models without exit heads get depth 12 only.

Per budget and query we store (label-free quantities first):
  top10_idx, top10_sim : the 10 most similar gallery images (raw ranking, no label-based filtering)
  cos_full, drift      : cos / L2 distance between the budget-b and the full-cost embedding of the same query
  sat                  : cos between this exit and the previous exit at the same resolution (CALM's saturation)
  clf_margin           : top-1 minus top-2 softmax prob. of the shared identity classifier (CALM's softmax response)
  ap, r1               : average precision and rank-1 under the Market-1501 protocol (labels; for evaluation only)
Splits: --split val (held-out training identities from make_split.py) or --split test (Market query / gallery).

  python iter2_embed.py --data C:/Users/user/data/Market-1501-v15.09.15 --ckpt runs2/dex_s0/last.pth \
      --split val --split-file runs2/split_seed0.json --out runs2/dex_s0/val_stats.npz
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import ImageSet, ReIDViT, build_transforms, parse_market_dir, vit_gflops
from mechanism import cache_images

RES = ((256, 128), (224, 112), (192, 96), (160, 80), (128, 64))


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--split-file", default="runs2/split_seed0.json")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args()


def gflops(model, hw, depth, merge_counts=None):
    """Analytic backbone cost of a query that stops after `depth` blocks at input size hw."""
    v = model.vit
    ph, pw = v.patch_embed.patch_size
    n = (hw[0] // ph) * (hw[1] // pw)
    counts = merge_counts[:depth] if merge_counts else [(n + 1, n + 1)] * depth
    g = vit_gflops(model, counts)
    return g - (v.patch_embed.num_patches - n) * (ph * pw * 3) * v.embed_dim / 1e9


@torch.no_grad()
def run_budget(model, x, hw, mode, device, batch):
    """Returns {depth: L2-normalised embedding} and {depth: classifier softmax margin}."""
    embs, margins = {}, {}
    for s in range(0, x.shape[0], batch):
        xb = x[s:s + batch].to(device).float()
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            if model.exits:
                feat, bn, _, ex = model(xb, mode, 1.0, None if hw == (256, 128) else hw, exits=True)
            else:
                feat, bn, _ = model(xb, mode, 1.0, None if hw == (256, 128) else hw)
                ex = []
        for d, b in [(l, b) for l, _, b, _ in ex] + [(12, bn)]:
            p = model.classifier(b.float()).softmax(1).topk(2, dim=1).values
            embs.setdefault(d, []).append(F.normalize(b.float(), dim=1).cpu())
            margins.setdefault(d, []).append((p[:, 0] - p[:, 1]).cpu())
    return {d: torch.cat(v) for d, v in embs.items()}, {d: torch.cat(v) for d, v in margins.items()}


@torch.no_grad()
def rank_stats(q, g, qp, gp, qc, gc, device, chunk=512):
    """Raw top-10 (label-free) and protocol AP / rank-1 per query (same id and same camera ignored)."""
    gd = g.to(device)
    gp_t, gc_t = torch.as_tensor(gp, device=device), torch.as_tensor(gc, device=device)
    idx10, sim10, ap, r1 = [], [], [], []
    for s in range(0, q.shape[0], chunk):
        sim = q[s:s + chunk].to(device) @ gd.T
        t = sim.topk(10, dim=1)
        idx10.append(t.indices.cpu())
        sim10.append(t.values.cpu())
        pq = torch.as_tensor(qp[s:s + chunk], device=device)[:, None]
        cq = torch.as_tensor(qc[s:s + chunk], device=device)[:, None]
        junk = (gp_t[None] == pq) & (gc_t[None] == cq)
        match = (gp_t[None] == pq) & ~junk
        order = torch.where(junk, torch.full_like(sim, -9), sim).argsort(dim=1, descending=True)
        m = match.gather(1, order)[:, : gd.shape[0] - 0]
        valid = ~junk.gather(1, order)
        # drop the junk positions from the ranked list, then AP over the remaining ranks
        cm = (m & valid).float()
        pos = torch.cumsum(valid.float(), 1)            # rank among non-junk items
        hits = torch.cumsum(cm, 1)
        n = cm.sum(1)
        apq = ((hits / pos) * cm).sum(1) / n.clamp(min=1)
        apq[n == 0] = float("nan")
        ap.append(apq.cpu())
        first = torch.where(valid, m.float(), torch.zeros_like(cm))
        r1.append(first[:, 0].cpu())
    return torch.cat(idx10), torch.cat(sim10), torch.cat(ap), torch.cat(r1)


def main():
    a = get_args()
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    ex = [int(s) for s in str(ck["args"].get("exits", "") or "").split(",") if s.strip()]
    model = ReIDViT(ck["args"]["model"], ck["num_classes"], (256, 128), pretrained=False, exits=ex)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    cfg = model.vit.pretrained_cfg
    _, tf = build_transforms((256, 128), cfg.get("mean", (0.5,) * 3), cfg.get("std", (0.5,) * 3))
    if a.split == "test":
        q_items = parse_market_dir(os.path.join(a.data, "query"))
        g_items = parse_market_dir(os.path.join(a.data, "bounding_box_test"))
    else:
        sp = json.load(open(a.split_file))
        tr = {os.path.basename(p): (p, pid, c) for p, pid, c in parse_market_dir(os.path.join(a.data, "bounding_box_train"))}
        q_items, g_items = [tr[n] for n in sp["val_query"]], [tr[n] for n in sp["val_gallery"]]
    kw = dict(batch_size=a.batch, shuffle=False, num_workers=a.workers)
    (qx, qp, qc), (gx, gp, gc) = [cache_images(DataLoader(ImageSet(it, tf), **kw)) for it in (q_items, g_items)]

    gall, _ = run_budget(model, gx, (256, 128), "none", device, a.batch)
    gf = gall[12]
    qfull, _ = run_budget(model, qx, (256, 128), "none", device, a.batch)
    out = {"qp": qp, "qc": qc, "gp": gp, "gc": gc, "n_gallery": np.array(gf.shape[0])}
    full_top1 = rank_stats(qfull[12], gf, qp, gp, qc, gc, device)[0][:, 0].numpy()
    names = []
    settings = [(hw, "none", None) for hw in RES] + [((256, 128), "merge_r", 11)]
    for hw, mode, r in settings:
        model.tome_r = r or 0
        embs, margins = run_budget(model, qx, hw, mode, device, a.batch)
        merge_counts = list(model.last_counts) if mode == "merge_r" else None
        prev = None
        for d in sorted(embs):
            e = embs[d]
            name = f"{'m11' if mode == 'merge_r' else f'{hw[0]}x{hw[1]}'}_d{d}"
            i10, s10, ap, r1 = rank_stats(e, gf, qp, gp, qc, gc, device)
            out[name + "/top10_idx"] = i10.numpy().astype(np.int32)
            out[name + "/top10_sim"] = s10.numpy().astype(np.float32)
            out[name + "/ap"], out[name + "/r1"] = ap.numpy(), r1.numpy()
            out[name + "/cos_full"] = (e * qfull[12]).sum(1).numpy()
            out[name + "/drift"] = (e - qfull[12]).norm(dim=1).numpy()
            out[name + "/sat"] = ((e * prev).sum(1).numpy() if prev is not None else np.full(len(e), np.nan))
            out[name + "/clf_margin"] = margins[d].numpy()
            out[name + "/gflops"] = np.array(gflops(model, hw, d, merge_counts))
            prev = e
            names.append(name)
            print(f"{name}: {out[name + '/gflops']:.3f} G  mAP {np.nanmean(ap.numpy()) * 100:.2f}  "
                  f"R1 {r1.mean() * 100:.2f}  top-1 same as full {np.mean(i10[:, 0].numpy() == full_top1) * 100:.1f}",
                  flush=True)
    out["budgets"] = np.array(names)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
