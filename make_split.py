"""Iteration 2 development split: hold out training identities for validation (never touches the test set).

The 751 Market-1501 training identities are split exactly as in nonlinear_map.py (numpy default_rng(0), 20 %):
601 FIT identities (used to train development models) and 150 VAL identities (used for every design decision).
VAL images form a retrieval benchmark of their own: for each (identity, camera) pair one image is a query, the
remaining VAL images are the gallery. As in Market-1501, same-identity same-camera gallery images are ignored
at evaluation time, so a query needs a match in another camera to count.

  python make_split.py --data C:/Users/user/data/Market-1501-v15.09.15 --out runs2/split_seed0.json
"""
import argparse
import json
import os

import numpy as np

from common import parse_market_dir

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")

items = parse_market_dir(os.path.join(a.data, "bounding_box_train"))
tp = np.array([pid for _, pid, _ in items])
ids = np.unique(tp)
val_ids = set(np.random.default_rng(0).choice(ids, size=int(round(len(ids) * 0.2)), replace=False).tolist())
fit = sorted(int(i) for i in ids if i not in val_ids)

rng = np.random.default_rng(1)
query, gallery = [], []
by_pc = {}
for path, pid, cam in items:
    if pid in val_ids:
        by_pc.setdefault((pid, cam), []).append(os.path.basename(path))
for key in sorted(by_pc):
    names = sorted(by_pc[key])
    q = names[rng.integers(len(names))]
    query.append(q)
    gallery += [n for n in names if n != q]
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump({"fit_pids": fit, "val_pids": sorted(int(i) for i in val_ids), "val_query": query,
           "val_gallery": sorted(gallery)}, open(a.out, "w"), indent=0)
print(f"FIT {len(fit)} ids; VAL {len(val_ids)} ids, {len(query)} queries, {len(gallery)} gallery images")
