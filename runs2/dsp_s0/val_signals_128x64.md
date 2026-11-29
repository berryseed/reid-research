# Label-free signals of AP loss at 128x64 (dsp_s0, VAL)

621 queries; 18.7 % lose more than 1 AP point at 128x64.

| signal | AUROC (AP loss > 1) | cascade p = 0.1: GFLOPs / mAP / gain vs frontier | p = 0.2 |
| --- | --- | --- | --- |
| bn_norm (low = risky) | 0.532 | 1.013 / 92.08 / -0.30 | 1.306 / 92.20 / -0.51 |
| feat_norm (low = risky) | 0.406 | 1.013 / 92.02 / -0.37 | 1.306 / 92.19 / -0.53 |
| flip_cos (low = risky) | 0.626 | 1.733 / 92.14 / -0.83 | 2.026 / 92.28 / -0.90 |
| top1_sim (low = risky) | 0.671 | 1.013 / 92.40 / +0.02 | 1.306 / 92.47 / -0.25 |
| oracle | 1.000 | 1.013 / 93.61 / +1.23 | 1.306 / 93.89 / +1.17 |
| learned linear probe on the cheap embedding (5-fold cross-fitted) | 0.658 | 1.013 / 92.30 / -0.08 | 1.306 / 92.34 / -0.38 |

flip_cos needs a second cheap pass; its cost is included.
