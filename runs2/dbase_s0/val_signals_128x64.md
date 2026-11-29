# Label-free signals of AP loss at 128x64 (dbase_s0, VAL)

621 queries; 51.2 % lose more than 1 AP point at 128x64.

| signal | AUROC (AP loss > 1) | cascade p = 0.1: GFLOPs / mAP / gain vs frontier | p = 0.2 |
| --- | --- | --- | --- |
| bn_norm (low = risky) | 0.497 | 1.013 / 81.61 / -4.69 | 1.306 / 82.81 / -7.01 |
| feat_norm (low = risky) | 0.563 | 1.013 / 82.17 / -4.13 | 1.306 / 84.01 / -5.81 |
| flip_cos (low = risky) | 0.624 | 1.733 / 81.95 / -10.50 | 2.026 / 84.03 / -8.97 |
| top1_sim (low = risky) | 0.776 | 1.013 / 84.57 / -1.73 | 1.306 / 87.54 / -2.27 |
| oracle | 1.000 | 1.013 / 86.94 / +0.64 | 1.306 / 90.74 / +0.92 |

flip_cos needs a second cheap pass; its cost is included.
