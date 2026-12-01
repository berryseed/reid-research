"""Iteration 3: present MSMT17 in Market-1501 folder layout (hard links, no copies) so every existing tool works.

MSMT17 (Wei et al., CVPR 2018) is distributed by its owners under a signed release agreement (academic research
only, no redistribution, no images in publications). This script only re-links the user's own copy.

Expected input (V1 or V2 release): a folder containing list_train.txt, list_val.txt, list_query.txt and
list_gallery.txt (lines "<relative image path> <identity>") and the image folders they refer to
(train/ + test/ in V1, mask_train_v2/ + mask_test_v2/ in V2). The camera index is the third underscore-separated
field of the file name (e.g. 0000_000_01_0303morning_0015_0.jpg -> camera 1).

Standard protocol (asserted): training = train + val lists, 32,621 images of 1,041 identities; query 11,659;
gallery 82,161 (3,060 test identities). Every linked image is decoded once. Refuses to overwrite.
UNTESTED until the data arrives: the asserts are the check.

  python -I make_msmt17_market.py --src C:/Users/user/data/MSMT17_V1 --out C:/Users/user/data/MSMT17-market
"""
import argparse
import os

from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")


def find(name):
    for d, _, fs in os.walk(a.src):
        if name in fs:
            return os.path.join(d, name)
    raise SystemExit(f"{name} not found under {a.src}")


def read_list(name):
    path = find(name)
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            rel, pid = line.split()
            rows.append((rel, int(pid)))
    return os.path.dirname(path), rows


def resolve(base, rel, candidates):
    for c in candidates:
        f = os.path.join(base, c, rel)
        if os.path.exists(f):
            return f
    raise SystemExit(f"image not found for list entry {rel} (tried {candidates} under {base})")


base, tr = read_list("list_train.txt")
_, va = read_list("list_val.txt")
_, qu = read_list("list_query.txt")
_, ga = read_list("list_gallery.txt")
train_dirs, test_dirs = ("train", "mask_train_v2", ""), ("test", "mask_test_v2", "")
sets = {"bounding_box_train": [(resolve(base, r, train_dirs), pid) for r, pid in tr + va],
        "query": [(resolve(base, r, test_dirs), pid) for r, pid in qu],
        "bounding_box_test": [(resolve(base, r, test_dirs), pid) for r, pid in ga]}
n_train_ids = len({pid for _, pid in sets["bounding_box_train"]})
counts = {k: len(v) for k, v in sets.items()}
print("counts", counts, "train identities", n_train_ids)
assert counts == {"bounding_box_train": 32621, "query": 11659, "bounding_box_test": 82161}, counts
assert n_train_ids == 1041, n_train_ids
for d, items in sets.items():
    os.makedirs(os.path.join(a.out, d))
    for n, (src, pid) in enumerate(items):
        cam = int(os.path.basename(src).split("_")[2])
        with Image.open(src) as im:
            im.convert("RGB").load()
        os.link(src, os.path.join(a.out, d, f"{pid + 1:05d}_c{cam}s1_{n:07d}_00.jpg"))
print("linked and decoded", sum(counts.values()), "images into", a.out)
