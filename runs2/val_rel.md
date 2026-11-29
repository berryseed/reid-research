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

# dsprel_s0 (runs2/dsprel_s0/val_stats.npz); consistency = id
621 valid queries of 630; gallery 1730; one search = 0.0007 G

## A. Fixed budgets
| budget | GFLOPs | mAP | R1 | top-1 consistent | mean drift |
| --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 2.930 | 92.63 | 96.78 | 100.0 | 0.000 |
| 224x112_d12 | 2.221 | 92.49 | 96.78 | 99.7 | 0.176 |
| 192x96_d12 | 1.620 | 92.28 | 96.62 | 99.2 | 0.213 |
| m11_d12 | 1.407 | 92.03 | 97.10 | 99.7 | 0.270 |
| 160x80_d12 | 1.122 | 92.16 | 96.30 | 99.2 | 0.272 |
| 128x64_d12 | 0.720 | 91.47 | 96.14 | 99.0 | 0.369 |

Fixed-budget frontier: 128x64_d12 (0.72 G, 91.47), 160x80_d12 (1.12 G, 92.16), 192x96_d12 (1.62 G, 92.28), 224x112_d12 (2.22 G, 92.49), 256x128_d12 (2.93 G, 92.63)

## A2. Is the cheap budgets' AP loss concentrated (few hard queries) or diffuse? (labels; descriptive)
| budget | mean AP loss vs full (points) | share of queries with any loss | share of the total loss from the worst 10 % | from the worst 30 % | mAP if the worst 10 % were escalated to full |
| --- | --- | --- | --- | --- | --- |
| 224x112_d12 | 0.13 | 16.9 % | 97.1 % | 100.0 % | 93.16 |
| 192x96_d12 | 0.35 | 18.7 % | 95.7 % | 100.0 % | 93.18 |
| m11_d12 | 0.59 | 24.2 % | 88.9 % | 100.0 % | 93.01 |
| 160x80_d12 | 0.47 | 21.7 % | 91.4 % | 100.0 % | 93.11 |
| 128x64_d12 | 1.15 | 22.7 % | 89.5 % | 100.0 % | 93.17 |

## H. Two-stage cascade without reuse: cheap budget c, escalate a fraction p to full (cost g_c + p * g_full)
Signals use only the cheap pass. 'learned' = logistic model on the cheap similarity profile predicting an AP loss > 1 point, cross-fitted over two halves of the queries (labels of held-out identities).
| cheap | signal | p | mean GFLOPs | mAP | fixed frontier | gain |
| --- | --- | --- | --- | --- | --- | --- |
| 128x64_d12 | top-1 sim (E17) | 0.05 | 0.867 | 91.73 | 91.72 | +0.00 |
| 128x64_d12 | top-1 sim (E17) | 0.1 | 1.013 | 91.73 | 91.97 | -0.24 |
| 128x64_d12 | top-1 sim (E17) | 0.2 | 1.306 | 91.88 | 92.20 | -0.33 |
| 128x64_d12 | top-1 sim (E17) | 0.3 | 1.599 | 92.20 | 92.27 | -0.08 |
| 128x64_d12 | margin s1-s2 | 0.05 | 0.867 | 91.55 | 91.72 | -0.17 |
| 128x64_d12 | margin s1-s2 | 0.1 | 1.013 | 91.56 | 91.97 | -0.41 |
| 128x64_d12 | margin s1-s2 | 0.2 | 1.306 | 91.66 | 92.20 | -0.54 |
| 128x64_d12 | margin s1-s2 | 0.3 | 1.599 | 91.82 | 92.27 | -0.45 |
| 128x64_d12 | learned AP-loss risk | 0.05 | 0.867 | 91.72 | 91.72 | -0.01 |
| 128x64_d12 | learned AP-loss risk | 0.1 | 1.013 | 91.80 | 91.97 | -0.18 |
| 128x64_d12 | learned AP-loss risk | 0.2 | 1.306 | 91.93 | 92.20 | -0.28 |
| 128x64_d12 | learned AP-loss risk | 0.3 | 1.599 | 92.15 | 92.27 | -0.13 |
| 128x64_d12 | oracle AP loss | 0.05 | 0.867 | 92.80 | 91.72 | +1.07 |
| 128x64_d12 | oracle AP loss | 0.1 | 1.013 | 93.17 | 91.97 | +1.20 |
| 128x64_d12 | oracle AP loss | 0.2 | 1.306 | 93.36 | 92.20 | +1.16 |
| 128x64_d12 | oracle AP loss | 0.3 | 1.599 | 93.37 | 92.27 | +1.10 |
| 128x64_d12 | random | 0.05 | 0.867 | 91.51 | 91.72 | -0.21 |
| 128x64_d12 | random | 0.1 | 1.013 | 91.63 | 91.97 | -0.34 |
| 128x64_d12 | random | 0.2 | 1.306 | 91.74 | 92.20 | -0.46 |
| 128x64_d12 | random | 0.3 | 1.599 | 91.78 | 92.27 | -0.49 |
| 160x80_d12 | top-1 sim (E17) | 0.05 | 1.268 | 92.32 | 92.20 | +0.12 |
| 160x80_d12 | top-1 sim (E17) | 0.1 | 1.415 | 92.36 | 92.23 | +0.13 |
| 160x80_d12 | top-1 sim (E17) | 0.2 | 1.708 | 92.36 | 92.31 | +0.05 |
| 160x80_d12 | top-1 sim (E17) | 0.3 | 2.001 | 92.36 | 92.42 | -0.05 |
| 160x80_d12 | margin s1-s2 | 0.05 | 1.268 | 92.18 | 92.20 | -0.02 |
| 160x80_d12 | margin s1-s2 | 0.1 | 1.415 | 92.23 | 92.23 | +0.00 |
| 160x80_d12 | margin s1-s2 | 0.2 | 1.708 | 92.36 | 92.31 | +0.05 |
| 160x80_d12 | margin s1-s2 | 0.3 | 2.001 | 92.34 | 92.42 | -0.07 |
| 160x80_d12 | learned AP-loss risk | 0.05 | 1.268 | 92.26 | 92.20 | +0.07 |
| 160x80_d12 | learned AP-loss risk | 0.1 | 1.415 | 92.28 | 92.23 | +0.05 |
| 160x80_d12 | learned AP-loss risk | 0.2 | 1.708 | 92.31 | 92.31 | -0.00 |
| 160x80_d12 | learned AP-loss risk | 0.3 | 2.001 | 92.41 | 92.42 | -0.01 |
| 160x80_d12 | oracle AP loss | 0.05 | 1.268 | 92.93 | 92.20 | +0.74 |
| 160x80_d12 | oracle AP loss | 0.1 | 1.415 | 93.11 | 92.23 | +0.88 |
| 160x80_d12 | oracle AP loss | 0.2 | 1.708 | 93.20 | 92.31 | +0.89 |
| 160x80_d12 | oracle AP loss | 0.3 | 2.001 | 93.20 | 92.42 | +0.78 |
| 160x80_d12 | random | 0.05 | 1.268 | 92.21 | 92.20 | +0.02 |
| 160x80_d12 | random | 0.1 | 1.415 | 92.24 | 92.23 | +0.01 |
| 160x80_d12 | random | 0.2 | 1.708 | 92.14 | 92.31 | -0.18 |
| 160x80_d12 | random | 0.3 | 2.001 | 92.22 | 92.42 | -0.20 |

## B. Oracles (cost includes the backbone only; mAP over valid queries)
| oracle | mean GFLOPs | mAP | fixed frontier at that cost |
| --- | --- | --- | --- |
| any budget, consistent (selector: knows the budget in advance) | 0.728 | 91.52 | 91.49 |
| any budget, no AP loss (selector: knows the budget in advance) | 0.938 | 93.66 | 91.85 |

