"""Iteration 2: seed-paired comparison of two 3-seed groups of per-query statistics (iter2_embed.py outputs).

For every budget present in both groups: mean +- sample std per group, the difference B - A (paired by seed
order), and the two noise ratios used throughout the project:
  comb.   = |diff| / sqrt(sd_A^2 + sd_B^2)
  paired  = |diff| / sd(paired differences)
Verdict: "clear" if both >= 2, "tie" if both < 2, "borderline" otherwise.

  python iter2_compare.py --a runs2/iter1_test/sp_mixed_s0.npz runs2/iter1_test/sp_mixed_s1.npz runs2/iter1_test/sp_mixed_s2.npz \
      --b runs2/final_test/final_mres236_s0.npz ... --out runs2/compare_test_mres236_vs_sp_mixed.md
"""
import argparse
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--a", nargs="+", required=True, help="group A files, in seed order")
p.add_argument("--b", nargs="+", required=True, help="group B files, in seed order")
p.add_argument("--name-a", default="A")
p.add_argument("--name-b", default="B")
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
if len(a.a) != len(a.b) or len(a.a) < 2:
    raise SystemExit("need the same number (>= 2) of files in both groups")


def maps(path):
    z = np.load(path)
    v = ~np.isnan(z["256x128_d12/ap"])
    return {str(n): float(np.nanmean(z[str(n) + "/ap"][v]) * 100) for n in z["budgets"]}


A, B = [maps(f) for f in a.a], [maps(f) for f in a.b]
names = [n for n in A[0] if all(n in m for m in A + B)]
L = [f"# Test mAP, {a.name_b} vs {a.name_a} ({len(A)} seeds, paired by seed order)", "",
     "Files A: " + ", ".join(a.a), "", "Files B: " + ", ".join(a.b), "",
     f"| budget | {a.name_a} | {a.name_b} | B - A | comb. | paired | verdict |",
     "| --- | --- | --- | --- | --- | --- | --- |"]
for n in names:
    x, y = np.array([m[n] for m in A]), np.array([m[n] for m in B])
    d = y - x
    comb = abs(d.mean()) / max(np.hypot(x.std(ddof=1), y.std(ddof=1)), 1e-9)
    pair = abs(d.mean()) / max(d.std(ddof=1), 1e-9)
    verdict = "clear" if comb >= 2 and pair >= 2 else "tie" if comb < 2 and pair < 2 else "borderline"
    L.append(f"| {n} | {x.mean():.2f} ± {x.std(ddof=1):.2f} | {y.mean():.2f} ± {y.std(ddof=1):.2f} | "
             f"{d.mean():+.2f} | {comb:.1f} | {pair:.1f} | {verdict} |")
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
