"""Iteration 3: iter2_embed.py with a streamed gallery, for test sets too large to cache in RAM
(RandPerson calconf root: 33k images; MSMT17: 94k images; 16 GB system RAM).

Identical output format and computation: the per-budget query statistics use iter2_embed's own run_budget,
rank_stats and gflops. Only the gallery differs in how it is read: batches are loaded from disk, rounded to fp16
exactly as iter2_embed's cache does, embedded at full cost with run_budget, and only the normalised embeddings are
kept (gallery images are never held in RAM). Queries are cached as before (they are embedded at six budgets).
Test split only (Market-1501 folder layout).

  python iter3_embed_stream.py --data C:/Users/user/data/RandPerson-reid/calconf --ckpt runs3/rp_sp_s0/last.pth \
      --out runs3/rp_test/calconf/rp_sp_s0.npz
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import ImageSet, ReIDViT, build_transforms, parse_market_dir
from iter2_embed import RES, gflops, rank_stats, run_budget
from mechanism import cache_images


@torch.no_grad()
def stream_gallery(model, loader, device, batch):
    feats, pids, cams = [], [], []
    for imgs, pid, cam in loader:
        feats.append(run_budget(model, imgs.half(), (256, 128), "none", device, batch)[0][12])
        pids.append(torch.as_tensor(pid))
        cams.append(torch.as_tensor(cam))
    return torch.cat(feats), torch.cat(pids).numpy(), torch.cat(cams).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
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
    q_items = parse_market_dir(os.path.join(a.data, "query"))
    g_items = parse_market_dir(os.path.join(a.data, "bounding_box_test"))
    kw = dict(batch_size=a.batch, shuffle=False, num_workers=a.workers)
    qx, qp, qc = cache_images(DataLoader(ImageSet(q_items, tf), **kw))
    gf, gp, gc = stream_gallery(model, DataLoader(ImageSet(g_items, tf), **kw), device, a.batch)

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
