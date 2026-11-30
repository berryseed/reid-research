# Leave-one-out AP-loss prediction at 128x64 (dmres196_s0, VAL)

2360 queries (150 identities); 24.7 % lose more than 1 AP point; fixed mAP full 92.38, 128x64 91.26.

| features | training fraction of the other folds | AUROC (grouped 5-fold) | cascade gain p = 0.1 | p = 0.2 |
| --- | --- | --- | --- | --- |
| top-1 similarity only | 1.0 | 0.684 | -0.11 | -0.28 |
| similarity profile | 0.25 | 0.678 | -0.16 | -0.23 |
| similarity profile | 0.5 | 0.682 | -0.17 | -0.19 |
| similarity profile | 1.0 | 0.688 | -0.20 | -0.19 |
| embedding + profile | 0.25 | 0.636 | -0.20 | -0.33 |
| embedding + profile | 0.5 | 0.663 | -0.22 | -0.33 |
| embedding + profile | 1.0 | 0.666 | -0.20 | -0.30 |

Oracle cascade gain at p = 0.1: +0.82
l2 = 1.0 for embedding features, 0.01 for profile features (fixed in advance, not tuned).
