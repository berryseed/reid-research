"""Iteration 2: measured latency of early-exit query budgets (run only on an idle machine).

For a model with exit heads, times one query that runs blocks 1..l, its exit head and a search against a gallery
of --gallery-size random unit vectors (cosine top-1), for every exit l and every resolution. CPU batch 1 (fp32) and
GPU batch 1 (AMP). The exit check itself (head + search) is timed separately, so the cost of checking an exit
that is not taken can be added to policies. Weights are random: latency does not depend on them.

  python iter2_latency.py --exits 3,4,5,6,7,8,9,10,11 --out runs2/latency_exits.csv
"""
import argparse
import csv
import os
import time

import torch
import torch.nn.functional as F

from common import ReIDViT
from mechanism import forward_res  # noqa: F401  (documents that low resolution follows the same path)


@torch.no_grad()
def blocks_upto(model, x, depth, hw):
    v = model.vit
    if hw != (256, 128):
        x = F.interpolate(x, size=hw, mode="bicubic", antialias=True, align_corners=False)
        x = v.patch_embed.proj(x)
        grid = x.shape[-2:]
        x = v.patch_embed.norm(x.flatten(2).transpose(1, 2))
        from timm.layers import resample_abs_pos_embed
        pos = resample_abs_pos_embed(v.pos_embed, tuple(grid), old_size=v.patch_embed.grid_size, num_prefix_tokens=1)
        x = torch.cat([v.cls_token.expand(x.shape[0], -1, -1), x], 1) + pos
    else:
        x = v._pos_embed(v.patch_embed(x))
    x = v.norm_pre(x)
    for blk in v.blocks[:depth]:
        x = blk(x)
    return x


@torch.no_grad()
def head_and_search(model, x, depth, gallery):
    cls = x[:, 0]
    if depth == len(model.vit.blocks):
        e = model.bnneck(model.vit.norm(cls))
    else:
        e = model.exit_bn[str(depth)](model.exit_norm[str(depth)](cls))
    s = F.normalize(e.float(), dim=1) @ gallery.T
    return s.topk(2, dim=1)


def timeit(fn, device, iters):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts.sort()
    return ts[len(ts) // 2] * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exits", default="3,4,5,6,7,8,9,10,11")
    p.add_argument("--gallery-size", type=int, default=15913)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    exits = [int(s) for s in a.exits.split(",")]
    model = ReIDViT("vit_small_patch16_224", 601, (256, 128), pretrained=False, exits=exits).eval()
    rows = []
    for dev, iters in (("cpu", 30), ("cuda", 200)):
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        device = torch.device(dev)
        model.to(device)
        x = torch.randn(1, 3, 256, 128, device=device)
        gallery = F.normalize(torch.randn(a.gallery_size, 384, device=device), dim=1)
        amp = dev == "cuda"
        for hw in ((256, 128), (192, 96), (160, 80), (128, 64)):
            for d in exits + [12]:
                def run(d=d, hw=hw):
                    with torch.autocast(device_type=dev, enabled=amp):
                        h = blocks_upto(model, x, d, hw)
                        head_and_search(model, h, d, gallery)
                with torch.autocast(device_type=dev, enabled=amp):
                    h = blocks_upto(model, x, d, hw)
                check = timeit(lambda: head_and_search(model, h, d, gallery), device, iters)
                rows.append({"device": dev, "res": f"{hw[0]}x{hw[1]}", "exit": d,
                             "ms_total": round(timeit(run, device, iters), 4), "ms_check": round(check, 4)})
                print(rows[-1], flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("threads", torch.get_num_threads(), "saved", a.out)


if __name__ == "__main__":
    main()
