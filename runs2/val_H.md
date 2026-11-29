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

## H. Two-stage cascade without reuse: cheap budget c, escalate a fraction p to full (cost g_c + p * g_full)
Signals use only the cheap pass. 'learned' = logistic model on the cheap similarity profile predicting an AP loss > 1 point, cross-fitted over two halves of the queries (labels of held-out identities).
| cheap | signal | p | mean GFLOPs | mAP | fixed frontier | gain |
| --- | --- | --- | --- | --- | --- | --- |
| 128x64_d12 | top-1 sim (E17) | 0.05 | 0.867 | 92.14 | 92.15 | -0.02 |
| 128x64_d12 | top-1 sim (E17) | 0.1 | 1.013 | 92.40 | 92.39 | +0.02 |
| 128x64_d12 | top-1 sim (E17) | 0.2 | 1.306 | 92.47 | 92.72 | -0.25 |
| 128x64_d12 | top-1 sim (E17) | 0.3 | 1.599 | 92.69 | 92.89 | -0.20 |
| 128x64_d12 | margin s1-s2 | 0.05 | 0.867 | 92.03 | 92.15 | -0.12 |
| 128x64_d12 | margin s1-s2 | 0.1 | 1.013 | 92.12 | 92.39 | -0.27 |
| 128x64_d12 | margin s1-s2 | 0.2 | 1.306 | 92.31 | 92.72 | -0.41 |
| 128x64_d12 | margin s1-s2 | 0.3 | 1.599 | 92.34 | 92.89 | -0.54 |
| 128x64_d12 | learned AP-loss risk | 0.05 | 0.867 | 92.11 | 92.15 | -0.04 |
| 128x64_d12 | learned AP-loss risk | 0.1 | 1.013 | 92.36 | 92.39 | -0.02 |
| 128x64_d12 | learned AP-loss risk | 0.2 | 1.306 | 92.52 | 92.72 | -0.20 |
| 128x64_d12 | learned AP-loss risk | 0.3 | 1.599 | 92.69 | 92.89 | -0.20 |
| 128x64_d12 | oracle AP loss | 0.05 | 0.867 | 93.15 | 92.15 | +1.00 |
| 128x64_d12 | oracle AP loss | 0.1 | 1.013 | 93.61 | 92.39 | +1.23 |
| 128x64_d12 | oracle AP loss | 0.2 | 1.306 | 93.89 | 92.72 | +1.17 |
| 128x64_d12 | oracle AP loss | 0.3 | 1.599 | 93.91 | 92.89 | +1.02 |
| 128x64_d12 | random | 0.05 | 0.867 | 92.06 | 92.15 | -0.09 |
| 128x64_d12 | random | 0.1 | 1.013 | 92.06 | 92.39 | -0.32 |
| 128x64_d12 | random | 0.2 | 1.306 | 92.20 | 92.72 | -0.52 |
| 128x64_d12 | random | 0.3 | 1.599 | 92.23 | 92.89 | -0.65 |
| 160x80_d12 | top-1 sim (E17) | 0.05 | 1.268 | 92.71 | 92.69 | +0.03 |
| 160x80_d12 | top-1 sim (E17) | 0.1 | 1.415 | 92.77 | 92.81 | -0.04 |
| 160x80_d12 | top-1 sim (E17) | 0.2 | 1.708 | 92.72 | 92.95 | -0.23 |
| 160x80_d12 | top-1 sim (E17) | 0.3 | 2.001 | 92.86 | 93.16 | -0.30 |
| 160x80_d12 | margin s1-s2 | 0.05 | 1.268 | 92.56 | 92.69 | -0.12 |
| 160x80_d12 | margin s1-s2 | 0.1 | 1.415 | 92.59 | 92.81 | -0.22 |
| 160x80_d12 | margin s1-s2 | 0.2 | 1.708 | 92.58 | 92.95 | -0.37 |
| 160x80_d12 | margin s1-s2 | 0.3 | 2.001 | 92.72 | 93.16 | -0.44 |
| 160x80_d12 | learned AP-loss risk | 0.05 | 1.268 | 92.59 | 92.69 | -0.10 |
| 160x80_d12 | learned AP-loss risk | 0.1 | 1.415 | 92.73 | 92.81 | -0.08 |
| 160x80_d12 | learned AP-loss risk | 0.2 | 1.708 | 92.74 | 92.95 | -0.21 |
| 160x80_d12 | learned AP-loss risk | 0.3 | 2.001 | 92.78 | 93.16 | -0.38 |
| 160x80_d12 | oracle AP loss | 0.05 | 1.268 | 93.32 | 92.69 | +0.64 |
| 160x80_d12 | oracle AP loss | 0.1 | 1.415 | 93.61 | 92.81 | +0.80 |
| 160x80_d12 | oracle AP loss | 0.2 | 1.708 | 93.75 | 92.95 | +0.80 |
| 160x80_d12 | oracle AP loss | 0.3 | 2.001 | 93.75 | 93.16 | +0.59 |
| 160x80_d12 | random | 0.05 | 1.268 | 92.53 | 92.69 | -0.16 |
| 160x80_d12 | random | 0.1 | 1.415 | 92.63 | 92.81 | -0.18 |
| 160x80_d12 | random | 0.2 | 1.708 | 92.66 | 92.95 | -0.30 |
| 160x80_d12 | random | 0.3 | 2.001 | 92.80 | 93.16 | -0.36 |

## B. Oracles (cost includes the backbone only; mAP over valid queries)
| oracle | mean GFLOPs | mAP | fixed frontier at that cost |
| --- | --- | --- | --- |
| any budget, consistent (selector: knows the budget in advance) | 0.721 | 91.93 | 91.92 |
| any budget, no AP loss (selector: knows the budget in advance) | 0.948 | 94.21 | 92.28 |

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

## H. Two-stage cascade without reuse: cheap budget c, escalate a fraction p to full (cost g_c + p * g_full)
Signals use only the cheap pass. 'learned' = logistic model on the cheap similarity profile predicting an AP loss > 1 point, cross-fitted over two halves of the queries (labels of held-out identities).
| cheap | signal | p | mean GFLOPs | mAP | fixed frontier | gain |
| --- | --- | --- | --- | --- | --- | --- |
| 128x64_d12 | top-1 sim (E17) | 0.05 | 0.867 | 82.53 | 82.93 | -0.40 |
| 128x64_d12 | top-1 sim (E17) | 0.1 | 1.013 | 84.57 | 86.30 | -1.73 |
| 128x64_d12 | top-1 sim (E17) | 0.2 | 1.306 | 87.54 | 89.82 | -2.27 |
| 128x64_d12 | top-1 sim (E17) | 0.3 | 1.599 | 89.44 | 92.06 | -2.62 |
| 128x64_d12 | margin s1-s2 | 0.05 | 0.867 | 80.85 | 82.93 | -2.09 |
| 128x64_d12 | margin s1-s2 | 0.1 | 1.013 | 81.34 | 86.30 | -4.96 |
| 128x64_d12 | margin s1-s2 | 0.2 | 1.306 | 82.99 | 89.82 | -6.83 |
| 128x64_d12 | margin s1-s2 | 0.3 | 1.599 | 84.24 | 92.06 | -7.82 |
| 128x64_d12 | learned AP-loss risk | 0.05 | 0.867 | 82.44 | 82.93 | -0.49 |
| 128x64_d12 | learned AP-loss risk | 0.1 | 1.013 | 84.27 | 86.30 | -2.03 |
| 128x64_d12 | learned AP-loss risk | 0.2 | 1.306 | 87.24 | 89.82 | -2.58 |
| 128x64_d12 | learned AP-loss risk | 0.3 | 1.599 | 89.30 | 92.06 | -2.76 |
| 128x64_d12 | oracle AP loss | 0.05 | 0.867 | 83.95 | 82.93 | +1.02 |
| 128x64_d12 | oracle AP loss | 0.1 | 1.013 | 86.94 | 86.30 | +0.64 |
| 128x64_d12 | oracle AP loss | 0.2 | 1.306 | 90.74 | 89.82 | +0.92 |
| 128x64_d12 | oracle AP loss | 0.3 | 1.599 | 92.87 | 92.06 | +0.81 |
| 128x64_d12 | random | 0.05 | 0.867 | 80.36 | 82.93 | -2.58 |
| 128x64_d12 | random | 0.1 | 1.013 | 80.90 | 86.30 | -5.40 |
| 128x64_d12 | random | 0.2 | 1.306 | 82.52 | 89.82 | -7.30 |
| 128x64_d12 | random | 0.3 | 1.599 | 83.79 | 92.06 | -8.26 |
| 160x80_d12 | top-1 sim (E17) | 0.05 | 1.268 | 89.74 | 89.61 | +0.14 |
| 160x80_d12 | top-1 sim (E17) | 0.1 | 1.415 | 90.72 | 90.45 | +0.28 |
| 160x80_d12 | top-1 sim (E17) | 0.2 | 1.708 | 91.83 | 92.40 | -0.57 |
| 160x80_d12 | top-1 sim (E17) | 0.3 | 2.001 | 92.41 | 92.95 | -0.54 |
| 160x80_d12 | margin s1-s2 | 0.05 | 1.268 | 89.09 | 89.61 | -0.52 |
| 160x80_d12 | margin s1-s2 | 0.1 | 1.415 | 89.45 | 90.45 | -1.00 |
| 160x80_d12 | margin s1-s2 | 0.2 | 1.708 | 89.83 | 92.40 | -2.58 |
| 160x80_d12 | margin s1-s2 | 0.3 | 2.001 | 90.28 | 92.95 | -2.67 |
| 160x80_d12 | learned AP-loss risk | 0.05 | 1.268 | 90.00 | 89.61 | +0.39 |
| 160x80_d12 | learned AP-loss risk | 0.1 | 1.415 | 90.83 | 90.45 | +0.38 |
| 160x80_d12 | learned AP-loss risk | 0.2 | 1.708 | 91.64 | 92.40 | -0.77 |
| 160x80_d12 | learned AP-loss risk | 0.3 | 2.001 | 92.39 | 92.95 | -0.56 |
| 160x80_d12 | oracle AP loss | 0.05 | 1.268 | 91.53 | 89.61 | +1.93 |
| 160x80_d12 | oracle AP loss | 0.1 | 1.415 | 92.73 | 90.45 | +2.28 |
| 160x80_d12 | oracle AP loss | 0.2 | 1.708 | 93.88 | 92.40 | +1.47 |
| 160x80_d12 | oracle AP loss | 0.3 | 2.001 | 94.21 | 92.95 | +1.26 |
| 160x80_d12 | random | 0.05 | 1.268 | 89.13 | 89.61 | -0.48 |
| 160x80_d12 | random | 0.1 | 1.415 | 89.40 | 90.45 | -1.04 |
| 160x80_d12 | random | 0.2 | 1.708 | 90.47 | 92.40 | -1.94 |
| 160x80_d12 | random | 0.3 | 2.001 | 90.91 | 92.95 | -2.04 |

## B. Oracles (cost includes the backbone only; mAP over valid queries)
| oracle | mean GFLOPs | mAP | fixed frontier at that cost |
| --- | --- | --- | --- |
| any budget, consistent (selector: knows the budget in advance) | 0.749 | 82.01 | 80.23 |
| any budget, no AP loss (selector: knows the budget in advance) | 1.244 | 95.14 | 89.47 |

