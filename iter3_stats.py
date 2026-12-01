"""Iteration 3: hierarchical bootstrap comparison of two groups of runs on the same queries (ITER3_PLAN.md, 1.3).

Inputs are per-query statistics files from iter2_embed.py (one file per seed; same query set in every file).
For each budget present in all files:
  point estimate  = mAP(B) - mAP(A), with per-query AP averaged over each group's seeds;
  95 % interval   = hierarchical bootstrap, R replicates: (1) resample seeds with replacement inside each group,
                    (2) resample query IDENTITIES with replacement (all queries of a person move together, so
                    correlated images of one person are not treated as independent evidence), (3) recompute;
  P(diff <= 0)    = share of replicates at or below zero (one-sided bootstrap tail, not an exact p-value).
Verdict: "B higher" / "B lower" if the interval excludes 0, otherwise "tie (interval contains 0)".
The iteration-1/2 noise ratios (combined std and paired std over seed means) are printed for continuity.

  python iter3_stats.py --a runs/sp_mixed... --b runs3/test/i3_nosd_s*.npz --name-a sp_mixed --name-b nosd --out ...
"""
import argparse
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--a", nargs="+", required=True, help="group A files (one per seed)")
p.add_argument("--b", nargs="+", required=True, help="group B files (one per seed)")
p.add_argument("--name-a", default="A")
p.add_argument("--name-b", default="B")
p.add_argument("--budgets", default="", help="comma-separated budget names (default: all shared)")
p.add_argument("--reps", type=int, default=10000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")

ZA, ZB = [np.load(f) for f in a.a], [np.load(f) for f in a.b]
qp = ZA[0]["qp"]
for z in ZA + ZB:
    if not np.array_equal(z["qp"], qp):
        raise SystemExit("files do not share the same query set")
shared = [str(n) for n in ZA[0]["budgets"] if all(str(n) in [str(m) for m in z["budgets"]] for z in ZA + ZB)]
budgets = [b for b in a.budgets.split(",") if b] or shared
valid = ~np.isnan(ZA[0]["256x128_d12/ap"])
ids, inv = np.unique(qp[valid], return_inverse=True)
n_q = np.bincount(inv).astype(float)
rng = np.random.default_rng(a.seed)
# identity resampling weights, shared by all budgets so that budgets are compared on the same replicates
W = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=a.reps).astype(float)
SA = rng.integers(0, len(ZA), size=(a.reps, len(ZA)))
SB = rng.integers(0, len(ZB), size=(a.reps, len(ZB)))

L = [f"# {a.name_b} vs {a.name_a}: hierarchical bootstrap (seeds, then query identities)", "",
     f"A ({len(ZA)} seeds): " + ", ".join(a.a), "", f"B ({len(ZB)} seeds): " + ", ".join(a.b), "",
     f"{valid.sum()} queries of {len(ids)} identities; {a.reps} replicates; 95 % percentile interval.", "",
     f"| budget | {a.name_a} mAP | {a.name_b} mAP | B − A | 95 % interval | P(B − A ≤ 0) | verdict | comb. / paired ratio |",
     "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for bname in budgets:
    XA = np.stack([z[bname + "/ap"][valid] for z in ZA]) * 100   # seeds x queries
    XB = np.stack([z[bname + "/ap"][valid] for z in ZB]) * 100
    est = XB.mean(0).mean() - XA.mean(0).mean()
    reps = np.empty(a.reps)
    for r in range(a.reps):
        d = XB[SB[r]].mean(0) - XA[SA[r]].mean(0)               # per-query difference for this seed draw
        s = np.bincount(inv, weights=d)                          # per-identity sums
        reps[r] = (W[r] @ s) / (W[r] @ n_q)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    pa, pb = XA.mean(1), XB.mean(1)                              # seed-level mAPs
    comb = abs(pb.mean() - pa.mean()) / max(np.hypot(pa.std(ddof=1), pb.std(ddof=1)), 1e-9) if len(pa) > 1 and len(pb) > 1 else float("nan")
    if len(pa) == len(pb) and len(pa) > 1:
        dd = pb - pa
        pair = abs(dd.mean()) / max(dd.std(ddof=1), 1e-9)
    else:
        pair = float("nan")
    verdict = "B higher" if lo > 0 else "B lower" if hi < 0 else "tie (interval contains 0)"
    L.append(f"| {bname} | {pa.mean():.2f} | {pb.mean():.2f} | {est:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
             f"{(reps <= 0).mean():.3f} | {verdict} | {comb:.1f} / {pair:.1f} |")
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
