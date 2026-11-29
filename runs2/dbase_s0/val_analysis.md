# dbase_s0 (runs2/dbase_s0/val_stats.npz)
621 valid queries of 630; gallery 1730; one search = 0.0007 G

## A. Fixed budgets
| budget | GFLOPs | mAP | R1 | top-1 consistent | mean drift |
| --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 2.930 | 93.80 | 97.91 | 100.0 | 0.000 |
| 224x112_d12 | 2.221 | 93.36 | 97.58 | 85.5 | 0.320 |
| 192x96_d12 | 1.620 | 92.24 | 96.78 | 78.6 | 0.453 |
| m11_d12 | 1.407 | 90.38 | 95.49 | 74.1 | 0.536 |
| 160x80_d12 | 1.122 | 88.79 | 94.36 | 68.8 | 0.637 |
| 128x64_d12 | 0.720 | 79.57 | 87.76 | 52.8 | 0.873 |

Fixed-budget frontier: 128x64_d12 (0.72 G, 79.57), 160x80_d12 (1.12 G, 88.79), m11_d12 (1.41 G, 90.38), 192x96_d12 (1.62 G, 92.24), 224x112_d12 (2.22 G, 93.36), 256x128_d12 (2.93 G, 93.80)

## B. Oracles (cost includes the backbone only; mAP over valid queries)
| oracle | mean GFLOPs | mAP | fixed frontier at that cost |
| --- | --- | --- | --- |
| any budget, consistent (selector: knows the budget in advance) | 1.094 | 85.65 | 88.15 |
| any budget, no AP loss (selector: knows the budget in advance) | 1.244 | 95.14 | 89.47 |

