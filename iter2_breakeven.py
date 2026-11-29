"""Iteration 2: how good must a per-query AP-loss predictor be for a cascade to beat fixed budgets? (VAL, CPU)

Synthetic predictors of controlled quality: score = rank-normalised true AP loss + Gaussian noise of scale sigma.
For each sigma (100 noise draws) we record the AUROC for "AP loss > 1 point" and the cascade gain at fraction p
(cheap budget, escalate the top-p scores to full cost, without reuse) over the fixed-budget frontier.
The break-even AUROC is where the mean gain crosses zero.

  python iter2_breakeven.py runs2/dsp_s0/val_stats.npz runs2/dbase_s0/val_stats.npz --out runs2/breakeven_val.md
"""
import argparse
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("stats", nargs="+")
p.add_argument("--res", default="128x64")
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
rng = np.random.default_rng(0)


def auroc(s, t):
    r = np.argsort(np.argsort(s)).astype(float)
    n1, n0 = t.sum(), (~t).sum()
    return (r[t].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)


L = [f"# Break-even predictor quality for a two-stage cascade from {a.res} (VAL)", ""]
for path in a.stats:
    z = np.load(path)
    cheap, full = f"{a.res}_d12", "256x128_d12"
    valid = ~np.isnan(z[full + "/ap"])
    apc, apf = z[cheap + "/ap"][valid], z[full + "/ap"][valid]
    loss = apf - apc
    y = loss > 0.01
    names = [str(n) for n in z["budgets"] if str(n).endswith("_d12")]
    fx = sorted((float(z[n + "/gflops"]), float(np.nanmean(z[n + "/ap"][valid]) * 100)) for n in names)
    front, best = [], -1
    for g, m in fx:
        if m > best:
            front.append((g, m))
            best = m
    frontier = lambda g: float(np.interp(g, [f[0] for f in front], [f[1] for f in front]))
    gc, gf = float(z[cheap + "/gflops"]), float(z[full + "/gflops"])
    base = np.argsort(np.argsort(loss)) / len(loss)            # rank-normalised oracle score in [0, 1]
    L += [f"## {os.path.basename(os.path.dirname(path))}", "",
          "| noise sigma | AUROC | gain at p = 0.1 | gain at p = 0.2 |", "| --- | --- | --- | --- |"]
    rows = []
    for sig in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 3.0):
        au, g1, g2 = [], [], []
        for _ in range(100):
            s = base + sig * rng.standard_normal(len(base))
            au.append(auroc(s, y))
            for pp, acc in ((0.1, g1), (0.2, g2)):
                o = np.argsort(-s)[: int(round(pp * len(s)))]
                apx = apc.copy()
                apx[o] = apf[o]
                acc.append(apx.mean() * 100 - frontier(gc + pp * gf))
        rows.append((np.mean(au), np.mean(g1), np.mean(g2)))
        L.append(f"| {sig} | {np.mean(au):.3f} | {np.mean(g1):+.2f} | {np.mean(g2):+.2f} |")
    r = np.array(rows)
    for col, pp in ((1, 0.1), (2, 0.2)):
        o = np.argsort(r[:, 0])
        be = np.interp(0, r[o, col], r[o, 0]) if (r[:, col] > 0).any() and (r[:, col] < 0).any() else float("nan")
        L.append(f"\nBreak-even AUROC at p = {pp}: about {be:.2f}")
    L.append("")
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
