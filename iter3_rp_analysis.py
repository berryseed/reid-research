"""Iteration 3, amendment A1 (G2, G3) and A4 (exploratory): resolution cost and AP-loss concentration on a second
dataset, with the same hierarchical bootstrap as iter3_stats.py (seeds within each group, then query identities).

Per group (one npz per seed from iter2_embed.py, all on the same query set):
  * mAP per budget (seed mean);
  * G2a: full - 128x64 mAP gap, 95 % interval, compared with the Market-1501 gap given by --market-gap;
  * G2b: Spearman correlation between per-query AP loss at 128x64 (AP_full - AP_128x64, seed-mean) and the query's
    native image height (read from --query-dir; root images are hard links to the source crops), 95 % interval;
  * G3 quantity: share of the total clipped 128x64 AP loss carried by the worst 10 % of queries (iteration-2
    definition, iter2_summary.py: computed per seed, then averaged), 95 % interval.
Pairwise (--contrast B:A, same seeds count not required): difference of the worst-10 % share, B - A, 95 % interval.
Statistics needing a sort per replicate use --reps (default 2000) replicates.

  python iter3_rp_analysis.py --query-dir C:/Users/user/data/RandPerson-reid/confirm/query \
      --group rp_sp "runs3/rp_test/confirm/rp_sp_s*.npz" --group rp_base "runs3/rp_test/confirm/rp_base_s*.npz" \
      --contrast rp_sp:rp_base --out runs3/rp_confirm_g2_g3.md
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image

from common import parse_market_dir

p = argparse.ArgumentParser()
p.add_argument("--query-dir", required=True)
p.add_argument("--group", nargs=2, action="append", metavar=("NAME", "GLOB"), required=True)
p.add_argument("--contrast", action="append", default=[], help="B:A, worst-10 %% share difference B - A")
p.add_argument("--cheap", default="128x64_d12")
p.add_argument("--market-gap", type=float, default=2.45)
p.add_argument("--reps", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
FULL = "256x128_d12"
rng = np.random.default_rng(a.seed)

items = parse_market_dir(a.query_dir)
heights = np.array([Image.open(pth).size[1] for pth, _, _ in items], dtype=float)
qp_dir = np.array([pid for _, pid, _ in items])

G = {}
for name, pat in a.group:
    files = sorted(glob.glob(pat))
    if not files:
        raise SystemExit(f"no files for {name}: {pat}")
    Z = [np.load(f) for f in files]
    for z in Z:
        if not np.array_equal(z["qp"], qp_dir):
            raise SystemExit(f"{name}: npz query order does not match {a.query_dir}")
    G[name] = {"files": files, "Z": Z}

valid = np.ones(len(qp_dir), bool)
for g in G.values():
    for z in g["Z"]:
        valid &= ~np.isnan(z[FULL + "/ap"]) & ~np.isnan(z[a.cheap + "/ap"])
qp, h = qp_dir[valid], heights[valid]
ids = np.unique(qp)
members = [np.flatnonzero(qp == i) for i in ids]
for g in G.values():
    g["full"] = np.stack([z[FULL + "/ap"][valid] for z in g["Z"]]) * 100
    g["cheap"] = np.stack([z[a.cheap + "/ap"][valid] for z in g["Z"]]) * 100
    g["budgets"] = [str(b) for b in g["Z"][0]["budgets"]]


def ranks(x):
    """Average ranks (ties share the mean of the ranks they span), as in the standard Spearman definition."""
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
    return (start + (cnt - 1) / 2.0)[inv]


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")          # undefined for a constant variable (e.g. Market-1501's uniform 128 px crops)
    return float(np.corrcoef(rx, ry)[0, 1])


def share10(loss_row):
    pos = np.sort(np.clip(loss_row, 0, None))[::-1]
    k10 = int(round(0.1 * len(pos)))
    return pos[:k10].sum() / max(pos.sum(), 1e-12) * 100


def stats(g, sidx, qidx):
    f, c = g["full"][sidx][:, qidx], g["cheap"][sidx][:, qidx]
    gap = f.mean() - c.mean()
    rho = spearman((f - c).mean(0), h[qidx])
    sh = np.mean([share10(f[k] - c[k]) for k in range(len(sidx))])
    return gap, rho, sh


draws = []
for _ in range(a.reps):
    pick = rng.integers(0, len(ids), len(ids))
    qidx = np.concatenate([members[i] for i in pick])
    draws.append((qidx, {n: rng.integers(0, len(g["Z"]), len(g["Z"])) for n, g in G.items()}))

allq = np.arange(len(qp))
R = {n: np.array([stats(g, sd[n], qidx) for qidx, sd in draws]) for n, g in G.items()}
P = {n: stats(g, np.arange(len(g["Z"])), allq) for n, g in G.items()}
ci = lambda v: np.percentile(v, [2.5, 97.5])

L = [f"# Second-dataset resolution cost and AP-loss concentration ({a.cheap} vs {FULL})", "",
     f"Queries: {valid.sum()} valid of {len(qp_dir)} ({len(ids)} identities) from `{a.query_dir}`; native query "
     f"height median {np.median(h):.0f} px (p5 {np.percentile(h, 5):.0f}, p95 {np.percentile(h, 95):.0f}). "
     f"Hierarchical bootstrap, {a.reps} replicates (seeds within group, then identities), 95 % percentile interval.", ""]
budgets = [b for b in G[next(iter(G))]["budgets"] if all(b in g["budgets"] for g in G.values())]
L += ["## mAP (seed mean, asymmetric: query at budget, full-cost gallery)", "",
      "| group | seeds | " + " | ".join(budgets) + " |", "| --- | --- | " + " | ".join("---" for _ in budgets) + " |"]
for n, g in G.items():
    v = valid
    L.append(f"| {n} | {len(g['Z'])} | " + " | ".join(
        f"{np.mean([np.nanmean(z[b + '/ap'][v]) for z in g['Z']]) * 100:.2f}" for b in budgets) + " |")
L += ["", f"## G2 / G3 quantities", "",
      f"| group | full - {a.cheap} gap | 95 % interval | gap > Market {a.market_gap}? | Spearman(loss, native height) | "
      "95 % interval | worst-10 % share of loss | 95 % interval |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for n in G:
    (gl, gh), (rl, rh), (sl, shh) = ci(R[n][:, 0]), ci(R[n][:, 1]), ci(R[n][:, 2])
    verdict = "yes (interval above)" if gl > a.market_gap else "no (interval below)" if gh < a.market_gap else "undecided"
    L.append(f"| {n} | {P[n][0]:.2f} | [{gl:.2f}, {gh:.2f}] | {verdict} | {P[n][1]:+.3f} | [{rl:+.3f}, {rh:+.3f}] | "
             f"{P[n][2]:.1f} % | [{sl:.1f}, {shh:.1f}] |")
if a.contrast:
    L += ["", "## Contrasts: worst-10 % share, B - A (same replicates)", "", "| B - A | estimate | 95 % interval | verdict |",
          "| --- | --- | --- | --- |"]
    for c in a.contrast:
        b, aa = c.split(":")
        d = R[b][:, 2] - R[aa][:, 2]
        lo, hi = ci(d)
        v = "B higher" if lo > 0 else "B lower" if hi < 0 else "tie (interval contains 0)"
        L.append(f"| {b} - {aa} | {P[b][2] - P[aa][2]:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {v} |")
L += ["", "Files: " + "; ".join(f"{n}: {', '.join(g['files'])}" for n, g in G.items())]
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
