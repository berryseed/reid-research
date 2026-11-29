"""Iteration 2: seed-aggregated summary of iter2_embed.py statistics (CPU only).

Groups files by name (seed suffix _s<k> removed). Per seed, then mean +- sample std:
  fixed mAP at each budget; AP-loss concentration at the cheap budget; two-stage cascade gains at p = 0.1 over
  the fixed frontier for the top-1-similarity signal and for the AP-loss oracle; AUROC of top-1 similarity for
  "AP loss > 1 point"; break-even AUROC (synthetic predictors); CALM calibration of the cascade fraction on
  UNLABELED queries: escalate the lowest top-1 similarities until the label-free top-1 inconsistency with the
  full-cost query is <= delta w.p. >= 1 - eps (LTT, fixed-sequence testing, Hoeffding-Bentkus), 100 random
  50/50 calibration / evaluation splits.

  python iter2_summary.py runs2/iter1_test/*.npz --cheap 128x64 --out runs2/summary_test.md
"""
import argparse
import math
import os
import re
from collections import defaultdict

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("stats", nargs="+")
p.add_argument("--cheap", default="128x64")
p.add_argument("--out", required=True)
p.add_argument("--eps", type=float, default=0.05)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
rng = np.random.default_rng(0)


def auroc(s, t):
    r = np.argsort(np.argsort(s, kind="mergesort")).astype(float)
    n1, n0 = t.sum(), (~t).sum()
    return (r[t].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)


def hb(rhat, n, delta):
    def h1(x, y):
        x = min(max(x, 1e-12), 1 - 1e-12)
        return x * math.log(x / y) + (1 - x) * math.log((1 - x) / (1 - y))
    ph = math.exp(-n * h1(rhat, delta)) if rhat < delta else 1.0
    k = math.ceil(n * rhat)
    cdf = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                       + i * math.log(delta) + (n - i) * math.log(1 - delta)) for i in range(k + 1))
    return min(ph, math.e * cdf)


R = defaultdict(lambda: defaultdict(list))
for path in a.stats:
    z = np.load(path)
    grp = re.sub(r"_s\d$", "", os.path.splitext(os.path.basename(path))[0] if path.endswith(".npz") and
                 "iter1_test" in path else os.path.basename(os.path.dirname(path)))
    names = [str(n) for n in z["budgets"]]
    full, cheap = "256x128_d12", f"{a.cheap}_d12"
    valid = ~np.isnan(z[full + "/ap"])
    ap = {n: z[n + "/ap"][valid] for n in names}
    g = {n: float(z[n + "/gflops"]) for n in names}
    for n in names:
        R[grp]["mAP " + n].append(ap[n].mean() * 100)
    fx = sorted((g[n], ap[n].mean() * 100) for n in names if n.endswith("_d12"))
    front, best = [], -1
    for gg, m in fx:
        if m > best:
            front.append((gg, m))
            best = m
    frontier = lambda x: float(np.interp(x, [f[0] for f in front], [f[1] for f in front]))
    loss = ap[full] - ap[cheap]
    pos = np.sort(np.clip(loss, 0, None))[::-1]
    k10 = int(round(0.1 * len(pos)))
    R[grp]["share of queries losing > 1 AP point"].append((loss > 0.01).mean() * 100)
    R[grp]["share of total loss in worst 10 %"].append(pos[:k10].sum() / max(pos.sum(), 1e-12) * 100)
    s1 = z[cheap + "/top10_sim"][valid][:, 0]
    y = loss > 0.01
    R[grp]["AUROC top-1 sim"].append(auroc(-s1, y))
    gfull, gc = g[full], g[cheap]
    for nm, score in (("top-1 sim", -s1), ("oracle", loss)):
        o = np.argsort(-score)[:k10]
        apx = ap[cheap].copy()
        apx[o] = ap[full][o]
        R[grp][f"cascade gain p=0.1, {nm}"].append(apx.mean() * 100 - frontier(gc + 0.1 * gfull))
    # pre-specified on VAL (2026-11-29, before any test result): cheap 128x64, escalate the 10 % lowest top-1
    # similarities to 192x96
    if "192x96_d12" in ap and cheap == "128x64_d12":
        o = np.argsort(s1)[:k10]
        apx = ap[cheap].copy()
        apx[o] = ap["192x96_d12"][o]
        R[grp]["PRE-SPECIFIED cascade 128x64 -> 192x96, p=0.1, top-1 sim: gain"].append(
            apx.mean() * 100 - frontier(gc + 0.1 * g["192x96_d12"]))
    base = np.argsort(np.argsort(loss)) / len(loss)
    pts = []
    for sig in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 3.0):
        au, gn = [], []
        for _ in range(30):
            sc = base + sig * rng.standard_normal(len(base))
            au.append(auroc(sc, y))
            o = np.argsort(-sc)[:k10]
            apx = ap[cheap].copy()
            apx[o] = ap[full][o]
            gn.append(apx.mean() * 100 - frontier(gc + 0.1 * gfull))
        pts.append((np.mean(au), np.mean(gn)))
    pts = np.array(sorted(pts))
    R[grp]["break-even AUROC (p=0.1)"].append(float(np.interp(0, pts[:, 1], pts[:, 0]))
                                              if (pts[:, 1] > 0).any() and (pts[:, 1] < 0).any() else float("nan"))
    # CALM calibration on unlabeled queries: label-free inconsistency = top-1 image differs from the full query's
    top1c, top1f = z[cheap + "/top10_idx"][valid][:, 0], z[full + "/top10_idx"][valid][:, 0]
    incons = (top1c != top1f).astype(float)
    order_all = np.argsort(s1)              # lowest similarity first = escalated first
    for delta in (0.05, 0.10, 0.20):
        res = []
        for _ in range(100):
            sh = rng.permutation(len(s1))
            cal, ev = sh[: len(sh) // 2], sh[len(sh) // 2:]
            chosen = 1.0
            for frac in np.linspace(1.0, 0.0, 41):        # from "escalate everything" (always valid) downwards
                thr = np.quantile(s1[cal], frac) if frac < 1 else np.inf
                esc = s1[cal] < thr
                risk = (incons[cal] * ~esc).mean()
                if hb(risk, len(cal), delta) > a.eps:
                    break
                chosen = frac
            thr = np.quantile(s1[cal], chosen) if chosen < 1 else np.inf
            esc = s1[ev] < thr
            apx = np.where(esc, ap[full][ev], ap[cheap][ev])
            cost = gc + esc.mean() * gfull
            res.append((cost, apx.mean() * 100, (incons[ev] * ~esc).mean(), apx.mean() * 100 - frontier(cost)))
        r = np.array(res)
        R[grp][f"CALM delta={delta}: GFLOPs"].append(r[:, 0].mean())
        R[grp][f"CALM delta={delta}: mAP"].append(r[:, 1].mean())
        R[grp][f"CALM delta={delta}: realised inconsistency %"].append(r[:, 2].mean() * 100)
        R[grp][f"CALM delta={delta}: trials violating delta %"].append((r[:, 2] > delta).mean() * 100)
        R[grp][f"CALM delta={delta}: gain vs frontier"].append(r[:, 3].mean())

keys = list(next(iter(R.values())).keys())
L = [f"# Seed-aggregated summary (cheap budget {a.cheap}); mean ± sample std over seeds", "",
     "| quantity | " + " | ".join(R) + " |", "| --- | " + " | ".join("---" for _ in R) + " |"]
for k in keys:
    cells = []
    for grp in R:
        v = np.array(R[grp].get(k, [np.nan]))
        cells.append(f"{np.nanmean(v):.2f} ± {np.nanstd(v, ddof=1):.2f}" if len(v) > 1 else f"{v[0]:.2f}")
    L.append(f"| {k} | " + " | ".join(cells) + " |")
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
