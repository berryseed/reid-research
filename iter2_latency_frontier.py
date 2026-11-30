"""Iteration 2, H7: accuracy against MEASURED single-query latency for every (resolution, exit) budget.

Latency of a fixed budget = runs2/latency_exits.csv 'ms_total' for that resolution and exit (blocks + head +
one gallery search). Merging budgets are not in the latency table and are skipped. For each model the
Pareto frontier (latency increasing, mAP increasing) is listed, and models are compared at latency targets by
the best fixed budget within the target.

  python iter2_latency_frontier.py runs2/dsp_s0/val_stats.npz runs2/dex_s0/val_stats.npz runs2/dspex_s0/val_stats.npz \
      --device cuda --out runs2/latency_frontier_val_cuda.md
"""
import argparse
import csv
import os

import re
from collections import defaultdict

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("stats", nargs="+")
p.add_argument("--latency", default="runs2/latency_exits.csv")
p.add_argument("--device", default="cuda")
p.add_argument("--targets", default="2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.3")
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
lat = {(r["res"], int(r["exit"])): float(r["ms_total"]) for r in csv.DictReader(open(a.latency)) if r["device"] == a.device}
targets = [float(x) for x in a.targets.split(",")]
L = [f"# mAP against measured single-query latency ({a.device}, batch 1)", "",
     "| model | " + " | ".join(f"<= {t} ms" for t in targets) + " |", "| --- | " + " | ".join("---" for _ in targets) + " |"]
fronts = []
groups = defaultdict(list)
for path in a.stats:
    z = np.load(path)
    base = os.path.basename(path)
    tag = os.path.basename(os.path.dirname(path)) if base == "val_stats.npz" else os.path.splitext(base)[0]
    v = ~np.isnan(z["256x128_d12/ap"])
    pts = []
    for n in z["budgets"]:
        n = str(n)
        if n.startswith("m11"):
            continue
        res, d = n.split("_d")
        if (res, int(d)) in lat:
            pts.append((lat[(res, int(d))], float(np.nanmean(z[n + "/ap"][v]) * 100), n))
    cells = []
    for t in targets:
        ok = [q for q in pts if q[0] <= t]
        cells.append(f"{max(ok, key=lambda q: q[1])[1]:.2f} ({max(ok, key=lambda q: q[1])[2]})" if ok else "—")
    L.append(f"| {tag} | " + " | ".join(cells) + " |")
    front, best = [], -1
    for q in sorted(pts):
        if q[1] > best:
            front.append(q)
            best = q[1]
    fronts.append((tag, front))
    groups[re.sub(r"_s\d+$", "", tag)].append({q[2]: q for q in pts})
L.append("")
if any(len(g) > 1 for g in groups.values()):
    L += ["## Mean over seeds (budget chosen on the seed-mean mAP; +- = std over seeds)", "",
          "| model (seeds) | " + " | ".join(f"<= {t} ms" for t in targets) + " |",
          "| --- | " + " | ".join("---" for _ in targets) + " |"]
    for g, runs in groups.items():
        names = set.intersection(*(set(r) for r in runs))
        mean = {n: (runs[0][n][0], float(np.mean([r[n][1] for r in runs])), float(np.std([r[n][1] for r in runs]))) for n in names}
        cells = []
        for t_ in targets:
            ok = [(n, v) for n, v in mean.items() if v[0] <= t_]
            if not ok:
                cells.append("—")
                continue
            n, v = max(ok, key=lambda q: q[1][1])
            cells.append(f"{v[1]:.2f} +- {v[2]:.2f} ({n})")
        L.append(f"| {g} ({len(runs)}) | " + " | ".join(cells) + " |")
    L.append("")
for tag, front in fronts:
    L.append(f"Frontier {tag}: " + ", ".join(f"{n} {l:.2f} ms {m:.2f}" for l, m, n in front))
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
