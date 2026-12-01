"""Iteration 3: identity-disjoint RandPerson protocol in Market-1501 folder layout (ITER3_PLAN.md amendment A1).

Source: RandPerson subset (Wang, Liao, Shao 2020; Apache-2.0), 132,145 images of 8,000 identities, file names
<id>_s<scene>_c<cam>_f<frame>.jpg. A "camera" here is a (scene, camera) pair: 19 in total.

Split (seed 20261201, fixed before any RandPerson result): identities shuffled, then
  TRAIN   800 identities (all images)              -> bounding_box_train
  DEV     1,000 identities                         -> development test
  CONFIRM 1,000 identities                         -> untouched confirmation test
  CALIB   1,000 identities                         -> calibration queries (CALM-style experiments)
  rest    4,200 identities                         -> reserve, unused
For each test identity, 2 query images from 2 different cameras (random); every other image is gallery.
Roots (hard links, no copies; Market names <pid>_c<cam>s1_<n>_00.jpg, pid = RandPerson id + 1):
  <out>/dev      TRAIN + DEV query/gallery
  <out>/confirm  TRAIN + CONFIRM query/gallery
  <out>/calconf  TRAIN + (CALIB + CONFIRM) query/gallery: calibration on CALIB queries, evaluation on CONFIRM
                 queries, one shared gallery (use only for pre-registered calibration experiments)
Every linked image is decoded once (integrity check). Refuses to overwrite.

  python -I make_randperson_split.py --src C:/Users/user/data/randperson/randperson_subset/randperson_subset \
      --out C:/Users/user/data/RandPerson-reid --split-json runs3/randperson_split.json
"""
import argparse
import collections
import json
import os
import random

from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--out", required=True)
p.add_argument("--split-json", required=True)
p.add_argument("--seed", type=int, default=20261201)
a = p.parse_args()
if os.path.exists(a.out) or os.path.exists(a.split_json):
    raise SystemExit("refusing to overwrite an existing output")

files = sorted(f for f in os.listdir(a.src) if f.endswith(".jpg"))
cams = sorted({f.split("_")[1] + f.split("_")[2] for f in files})
cam_idx = {c: i + 1 for i, c in enumerate(cams)}
by_id = collections.defaultdict(list)
for f in files:
    by_id[f.split("_")[0]].append(f)
ids = sorted(by_id)
rng = random.Random(a.seed)
rng.shuffle(ids)
parts = {"train": ids[:800], "dev": ids[800:1800], "confirm": ids[1800:2800], "calib": ids[2800:3800],
         "reserve": ids[3800:]}


def query_gallery(id_list):
    q, g = [], []
    for i in id_list:
        fs = sorted(by_id[i])
        rng.shuffle(fs)
        chosen, seen = [], set()
        for f in fs:
            c = f.split("_")[1] + f.split("_")[2]
            if c not in seen and len(chosen) < 2:
                chosen.append(f)
                seen.add(c)
        q += chosen
        g += [f for f in fs if f not in chosen]
    return sorted(q), sorted(g)


split = {"seed": a.seed, "source": a.src, "cameras": cam_idx, "ids": parts, "train": sorted(f for i in parts["train"] for f in by_id[i])}
for k in ("dev", "confirm", "calib"):
    split[k + "_query"], split[k + "_gallery"] = query_gallery(parts[k])
os.makedirs(os.path.dirname(a.split_json) or ".", exist_ok=True)


def market_name(f, n):
    pid, s, c, _ = f.split("_")
    return f"{int(pid) + 1:05d}_c{cam_idx[s + c]}s1_{n:06d}_00.jpg"


checked = set()


def link(fs, d):
    os.makedirs(d)
    for n, f in enumerate(fs):
        src = os.path.join(a.src, f)
        if f not in checked:
            with Image.open(src) as im:
                im.convert("RGB").load()          # raises on a truncated or corrupt file
            checked.add(f)
        os.link(src, os.path.join(d, market_name(f, n)))


roots = {"dev": ("dev",), "confirm": ("confirm",), "calconf": ("calib", "confirm")}
for root, ks in roots.items():
    r = os.path.join(a.out, root)
    link(split["train"], os.path.join(r, "bounding_box_train"))
    link(sorted(sum((split[k + "_query"] for k in ks), [])), os.path.join(r, "query"))
    link(sorted(sum((split[k + "_gallery"] for k in ks), [])), os.path.join(r, "bounding_box_test"))
    print(root, {d: len(os.listdir(os.path.join(r, d))) for d in ("bounding_box_train", "query", "bounding_box_test")})
json.dump(split, open(a.split_json, "w"), indent=0)
print("decoded", len(checked), "images without error; split saved to", a.split_json)
