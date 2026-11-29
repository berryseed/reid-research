# dbase_s0 (runs2/dbase_s0/val_stats.npz); consistency = ovl5
621 valid queries of 630; gallery 1730; one search = 0.0007 G

## A. Fixed budgets
| budget | GFLOPs | mAP | R1 | top-1 consistent | mean drift |
| --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 2.930 | 93.80 | 97.91 | 100.0 | 0.000 |
| 224x112_d12 | 2.221 | 93.36 | 97.58 | 56.8 | 0.320 |
| 192x96_d12 | 1.620 | 92.24 | 96.78 | 45.7 | 0.453 |
| m11_d12 | 1.407 | 90.38 | 95.49 | 36.2 | 0.536 |
| 160x80_d12 | 1.122 | 88.79 | 94.36 | 31.7 | 0.637 |
| 128x64_d12 | 0.720 | 79.57 | 87.76 | 19.3 | 0.873 |

Fixed-budget frontier: 128x64_d12 (0.72 G, 79.57), 160x80_d12 (1.12 G, 88.79), m11_d12 (1.41 G, 90.38), 192x96_d12 (1.62 G, 92.24), 224x112_d12 (2.22 G, 93.36), 256x128_d12 (2.93 G, 93.80)

## B. Oracles (cost includes the backbone only; mAP over valid queries)
| oracle | mean GFLOPs | mAP | fixed frontier at that cost |
| --- | --- | --- | --- |
| any budget, consistent (selector: knows the budget in advance) | 1.778 | 92.40 | 92.53 |
| any budget, no AP loss (selector: knows the budget in advance) | 1.244 | 95.14 | 89.47 |

# dsp_s0 (runs2/dsp_s0/val_stats.npz); consistency = ovl5
621 valid queries of 630; gallery 1730; one search = 0.0007 G

## A. Fixed budgets
| budget | GFLOPs | mAP | R1 | top-1 consistent | mean drift |
| --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 2.930 | 93.26 | 97.42 | 100.0 | 0.000 |
| 224x112_d12 | 2.221 | 93.31 | 97.91 | 75.0 | 0.187 |
| 192x96_d12 | 1.620 | 92.89 | 97.26 | 67.0 | 0.227 |
| m11_d12 | 1.407 | 92.81 | 97.58 | 59.9 | 0.281 |
| 160x80_d12 | 1.122 | 92.56 | 97.10 | 62.0 | 0.290 |
| 128x64_d12 | 0.720 | 91.92 | 97.10 | 51.2 | 0.385 |

Fixed-budget frontier: 128x64_d12 (0.72 G, 91.92), 160x80_d12 (1.12 G, 92.56), m11_d12 (1.41 G, 92.81), 192x96_d12 (1.62 G, 92.89), 224x112_d12 (2.22 G, 93.31)

## B. Oracles (cost includes the backbone only; mAP over valid queries)
| oracle | mean GFLOPs | mAP | fixed frontier at that cost |
| --- | --- | --- | --- |
| any budget, consistent (selector: knows the budget in advance) | 1.201 | 92.84 | 92.63 |
| any budget, no AP loss (selector: knows the budget in advance) | 0.948 | 94.21 | 92.28 |

