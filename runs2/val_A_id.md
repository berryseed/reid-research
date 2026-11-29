# dbase_s0 (runs2/dbase_s0/val_stats.npz); consistency = id
621 valid queries of 630; gallery 1730; one search = 0.0007 G

## A. Fixed budgets
| budget | GFLOPs | mAP | R1 | top-1 consistent | mean drift |
| --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 2.930 | 93.80 | 97.91 | 100.0 | 0.000 |
| 224x112_d12 | 2.221 | 93.36 | 97.58 | 99.7 | 0.320 |
| 192x96_d12 | 1.620 | 92.24 | 96.78 | 99.7 | 0.453 |
| m11_d12 | 1.407 | 90.38 | 95.49 | 98.9 | 0.536 |
| 160x80_d12 | 1.122 | 88.79 | 94.36 | 99.4 | 0.637 |
| 128x64_d12 | 0.720 | 79.57 | 87.76 | 93.7 | 0.873 |

Fixed-budget frontier: 128x64_d12 (0.72 G, 79.57), 160x80_d12 (1.12 G, 88.79), m11_d12 (1.41 G, 90.38), 192x96_d12 (1.62 G, 92.24), 224x112_d12 (2.22 G, 93.36), 256x128_d12 (2.93 G, 93.80)

## A2. Is the cheap budgets' AP loss concentrated (few hard queries) or diffuse? (labels; descriptive)
| budget | mean AP loss vs full (points) | share of queries with any loss | share of the total loss from the worst 10 % | from the worst 30 % | mAP if the worst 10 % were escalated to full |
| --- | --- | --- | --- | --- | --- |
| 224x112_d12 | 0.44 | 19.2 % | 93.0 % | 100.0 % | 94.41 |
| 192x96_d12 | 1.56 | 25.9 % | 82.7 % | 100.0 % | 94.16 |
| m11_d12 | 3.42 | 33.7 % | 76.9 % | 99.6 % | 93.36 |
| 160x80_d12 | 5.01 | 35.9 % | 72.1 % | 99.2 % | 92.73 |
| 128x64_d12 | 14.23 | 54.1 % | 50.0 % | 90.1 % | 86.94 |

## B. Oracles (cost includes the backbone only; mAP over valid queries)
| oracle | mean GFLOPs | mAP | fixed frontier at that cost |
| --- | --- | --- | --- |
| any budget, consistent (selector: knows the budget in advance) | 0.749 | 82.01 | 80.23 |
| any budget, no AP loss (selector: knows the budget in advance) | 1.244 | 95.14 | 89.47 |

# dsp_s0 (runs2/dsp_s0/val_stats.npz); consistency = id
621 valid queries of 630; gallery 1730; one search = 0.0007 G

## A. Fixed budgets
| budget | GFLOPs | mAP | R1 | top-1 consistent | mean drift |
| --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 2.930 | 93.26 | 97.42 | 100.0 | 0.000 |
| 224x112_d12 | 2.221 | 93.31 | 97.91 | 99.8 | 0.187 |
| 192x96_d12 | 1.620 | 92.89 | 97.26 | 99.5 | 0.227 |
| m11_d12 | 1.407 | 92.81 | 97.58 | 100.0 | 0.281 |
| 160x80_d12 | 1.122 | 92.56 | 97.10 | 99.5 | 0.290 |
| 128x64_d12 | 0.720 | 91.92 | 97.10 | 99.8 | 0.385 |

Fixed-budget frontier: 128x64_d12 (0.72 G, 91.92), 160x80_d12 (1.12 G, 92.56), m11_d12 (1.41 G, 92.81), 192x96_d12 (1.62 G, 92.89), 224x112_d12 (2.22 G, 93.31)

## A2. Is the cheap budgets' AP loss concentrated (few hard queries) or diffuse? (labels; descriptive)
| budget | mean AP loss vs full (points) | share of queries with any loss | share of the total loss from the worst 10 % | from the worst 30 % | mAP if the worst 10 % were escalated to full |
| --- | --- | --- | --- | --- | --- |
| 224x112_d12 | -0.06 | 16.1 % | 95.4 % | 100.0 % | 93.82 |
| 192x96_d12 | 0.36 | 19.0 % | 93.0 % | 100.0 % | 93.68 |
| m11_d12 | 0.45 | 21.7 % | 88.4 % | 100.0 % | 93.74 |
| 160x80_d12 | 0.70 | 20.9 % | 87.7 % | 100.0 % | 93.61 |
| 128x64_d12 | 1.34 | 24.0 % | 85.2 % | 100.0 % | 93.61 |

## B. Oracles (cost includes the backbone only; mAP over valid queries)
| oracle | mean GFLOPs | mAP | fixed frontier at that cost |
| --- | --- | --- | --- |
| any budget, consistent (selector: knows the budget in advance) | 0.721 | 91.93 | 91.92 |
| any budget, no AP loss (selector: knows the budget in advance) | 0.948 | 94.21 | 92.28 |

