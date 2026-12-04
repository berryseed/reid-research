"""Iteration 3: calibrated FIXED-budget versus calibrated ADAPTIVE (cascade) policies at equal risk.

Risk (label-free, as in CALM's textual consistency): a query is inconsistent if its top-1 gallery image differs
from the full-cost query's top-1. Guarantee sought: risk <= delta with probability >= 1 - eps, via Learn-then-Test
with Hoeffding-Bentkus p-values (same functions as iter2_summary.py).
  fixed:    budgets ordered from most to least expensive, fixed-sequence testing; choose the cheapest budget
            certified before the first failure; every query then uses that single budget.
  adaptive: for each cheap budget c, a CALM-style cascade (escalate the lowest top-1 similarities to full cost),
            escalation fraction calibrated by fixed-sequence testing from "escalate all" downwards; the best of
            the |C| cascades is chosen, with eps / |C| per cascade (Bonferroni), so the family stays valid.
Calibration and evaluation queries are split by IDENTITY (all queries of a person on one side), 100 random
50/50 splits per file; within a split, no unlabeled evaluation query influences the policy.

  python iter3_calib.py runs2/iter1_test/*.npz runs2/final_test/final_mres236_s*.npz --out runs3/calib_market.md

--fixed-split SPLIT.json (amendment A1, RandPerson calconf root): instead of random splits, calibrate on the queries
whose identity is in SPLIT["ids"][--cal-key] (file-name pid = id + --id-offset) and evaluate on all other queries.
One split per file; the violation column is then 0 or 100 per seed (guarantee held on the evaluation side or not).
"""
import argparse
import math
import os
import re
from collections import defaultdict

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("stats", nargs="+")
p.add_argument("--deltas", default="0.02,0.05,0.10")
p.add_argument("--eps", type=float, default=0.05)
p.add_argument("--splits", type=int, default=100)
p.add_argument("--fixed-split", default="")
p.add_argument("--cal-key", default="calib")
p.add_argument("--id-offset", type=int, default=1)
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
rng = np.random.default_rng(0)
FIXED = None
if a.fixed_split:
    import json
    FIXED = np.array([int(i) + a.id_offset for i in json.load(open(a.fixed_split))["ids"][a.cal_key]])
    a.splits = 1


def hb(rhat, n, delta):
    def h1(x, y):
        x = min(max(x, 1e-12), 1 - 1e-12)
        return x * math.log(x / y) + (1 - x) * math.log((1 - x) / (1 - y))
    ph = math.exp(-n * h1(rhat, delta)) if rhat < delta else 1.0
    k = math.ceil(n * rhat)
    cdf = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                       + i * math.log(delta) + (n - i) * math.log(1 - delta)) for i in range(k + 1))
    return min(ph, math.e * cdf)


FULL = "256x128_d12"
R = defaultdict(lambda: defaultdict(list))
for path in a.stats:
    z = np.load(path)
    grp = re.sub(r"_s\d+$", "", os.path.splitext(os.path.basename(path))[0])
    if grp == "val_stats":
        grp = os.path.basename(os.path.dirname(path))
    valid = ~np.isnan(z[FULL + "/ap"])
    names = [str(n) for n in z["budgets"] if str(n).endswith("_d12")]
    ap = {n: z[n + "/ap"][valid] for n in names}
    g = {n: float(z[n + "/gflops"]) if np.ndim(z[n + "/gflops"]) == 0 else float(np.mean(z[n + "/gflops"])) for n in names}
    top1 = {n: z[n + "/top10_idx"][valid][:, 0] for n in names}
    sim1 = {n: z[n + "/top10_sim"][valid][:, 0] for n in names}
    inc = {n: (top1[n] != top1[FULL]).astype(float) for n in names}
    qp = z["qp"][valid]
    ids = np.unique(qp)
    order = sorted(names, key=lambda n: -g[n])            # most expensive first
    cheap = [n for n in names if n != FULL]
    for delta in [float(x) for x in a.deltas.split(",")]:
        fx, ad = [], []
        for _ in range(a.splits):
            cal_ids = FIXED if FIXED is not None else rng.permutation(ids)[: len(ids) // 2]
            cal = np.isin(qp, cal_ids)
            ev = ~cal
            # fixed budget: fixed-sequence testing over budgets by decreasing cost
            chosen = FULL
            for n in order:
                if hb(inc[n][cal].mean(), cal.sum(), delta) > a.eps:
                    break
                chosen = n
            fx.append((g[chosen], ap[chosen][ev].mean() * 100, inc[chosen][ev].mean(), chosen))
            # adaptive: best calibrated cascade, Bonferroni over cheap budgets
            best = None
            for c in cheap:
                frac_ok = 1.0
                for frac in np.linspace(1.0, 0.0, 41):
                    thr = np.quantile(sim1[c][cal], frac) if frac < 1 else np.inf
                    esc = sim1[c][cal] < thr
                    if hb((inc[c][cal] * ~esc).mean(), cal.sum(), delta) > a.eps / len(cheap):
                        break
                    frac_ok = frac
                thr = np.quantile(sim1[c][cal], frac_ok) if frac_ok < 1 else np.inf
                cost_cal = g[c] + (sim1[c][cal] < thr).mean() * g[FULL]
                if best is None or cost_cal < best[0]:
                    best = (cost_cal, c, thr)
            _, c, thr = best
            esc = sim1[c][ev] < thr
            apx = np.where(esc, ap[FULL][ev], ap[c][ev])
            ad.append((g[c] + esc.mean() * g[FULL], apx.mean() * 100, (inc[c][ev] * ~esc).mean(), c))
        for nm, rs in (("fixed", fx), ("adaptive", ad)):
            arr = np.array([r[:3] for r in rs], dtype=float)
            R[(grp, delta)][nm + " GFLOPs"].append(arr[:, 0].mean())
            R[(grp, delta)][nm + " mAP"].append(arr[:, 1].mean())
            R[(grp, delta)][nm + " violations %"].append((arr[:, 2] > delta).mean() * 100)
            R[(grp, delta)][nm + " modal budget"].append(max(set(r[3] for r in rs), key=[r[3] for r in rs].count))

L = ["# Calibrated fixed-budget vs calibrated adaptive policies (label-free top-1 consistency, LTT + HB)", "",
     (f"FIXED split {a.fixed_split} (calibrate on ids[{a.cal_key}], evaluate on the rest); " if FIXED is not None else "") +
     f"eps = {a.eps}; {a.splits} identity-disjoint 50/50 calibration/evaluation splits per file; mean over splits, "
     "then mean ± std over seeds. Violations % = share of splits whose evaluation-side inconsistency exceeded delta.", "",
     "| model | delta | fixed GFLOPs | fixed mAP | fixed budget (modal) | fixed viol. % | adaptive GFLOPs | adaptive mAP | adaptive cheap budget (modal) | adaptive viol. % |",
     "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
fmt = lambda v: f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
for (grp, delta), d in R.items():
    L.append(f"| {grp} | {delta} | {fmt(d['fixed GFLOPs'])} | {fmt(d['fixed mAP'])} | {'/'.join(sorted(set(d['fixed modal budget'])))} | "
             f"{fmt(d['fixed violations %'])} | {fmt(d['adaptive GFLOPs'])} | {fmt(d['adaptive mAP'])} | "
             f"{'/'.join(sorted(set(d['adaptive modal budget'])))} | {fmt(d['adaptive violations %'])} |")
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
