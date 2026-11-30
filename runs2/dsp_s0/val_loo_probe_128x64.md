# Leave-one-out AP-loss prediction at 128x64 (dsp_s0, VAL)

2360 queries (150 identities); 23.1 % lose more than 1 AP point; fixed mAP full 93.36, 128x64 92.10.

| features | training fraction of the other folds | AUROC (grouped 5-fold) | cascade gain p = 0.1 | p = 0.2 |
| --- | --- | --- | --- | --- |
| top-1 similarity only | 1.0 | 0.710 | -0.06 | -0.19 |
| similarity profile | 0.25 | 0.711 | -0.11 | -0.19 |
| similarity profile | 0.5 | 0.709 | -0.07 | -0.21 |
| similarity profile | 1.0 | 0.714 | -0.03 | -0.19 |
| embedding + profile | 0.25 | 0.596 | -0.16 | -0.36 |
| embedding + profile | 0.5 | 0.631 | -0.10 | -0.20 |
| embedding + profile | 1.0 | 0.641 | -0.12 | -0.24 |

Oracle cascade gain at p = 0.1: +0.83
l2 = 1.0 for embedding features, 0.01 for profile features (fixed in advance, not tuned).
