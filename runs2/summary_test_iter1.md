# Seed-aggregated summary (cheap budget 128x64); mean ± sample std over seeds

| quantity | base_e216 | base | sp_mixed |
| --- | --- | --- | --- |
| mAP 256x128_d12 | 85.11 ± 0.15 | 84.45 ± 0.49 | 83.95 ± 0.15 |
| mAP 224x112_d12 | 84.28 ± 0.12 | 83.67 ± 0.49 | 83.91 ± 0.16 |
| mAP 192x96_d12 | 82.06 ± 0.18 | 81.38 ± 0.35 | 83.60 ± 0.14 |
| mAP 160x80_d12 | 75.72 ± 0.51 | 75.82 ± 0.43 | 83.01 ± 0.15 |
| mAP 128x64_d12 | 57.45 ± 2.34 | 60.13 ± 2.69 | 81.50 ± 0.22 |
| mAP m11_d12 | 78.97 ± 0.10 | 77.42 ± 1.40 | 82.37 ± 0.27 |
| share of queries losing > 1 AP point | 80.55 ± 1.76 | 78.76 ± 2.87 | 40.24 ± 1.04 |
| share of total loss in worst 10 % | 30.39 ± 1.56 | 32.43 ± 2.11 | 60.50 ± 0.96 |
| AUROC top-1 sim | 0.78 ± 0.02 | 0.76 ± 0.00 | 0.64 ± 0.00 |
| cascade gain p=0.1, top-1 sim | -7.15 ± 0.99 | -5.85 ± 1.28 | -0.50 ± 0.01 |
| cascade gain p=0.1, oracle | -4.81 ± 1.04 | -3.42 ± 1.40 | 1.05 ± 0.05 |
| PRE-SPECIFIED cascade 128x64 -> 192x96, p=0.1, top-1 sim: gain | -1.84 ± 0.36 | -1.48 ± 0.43 | -0.13 ± 0.03 |
| break-even AUROC (p=0.1) | nan ± nan | nan ± nan | 0.84 ± 0.02 |
| CALM delta=0.05: GFLOPs | 3.02 ± 0.05 | 2.99 ± 0.03 | 0.80 ± 0.04 |
| CALM delta=0.05: mAP | 83.40 ± 0.24 | 82.77 ± 0.68 | 81.70 ± 0.17 |
| CALM delta=0.05: realised inconsistency % | 3.58 ± 0.12 | 3.70 ± 0.02 | 3.64 ± 0.11 |
| CALM delta=0.05: trials violating delta % | 3.67 ± 2.08 | 1.67 ± 0.58 | 2.00 ± 2.65 |
| CALM delta=0.05: gain vs frontier | -1.71 ± 0.26 | -1.67 ± 0.45 | -0.10 ± 0.12 |
| CALM delta=0.1: GFLOPs | 2.44 ± 0.01 | 2.35 ± 0.01 | 0.72 ± 0.00 |
| CALM delta=0.1: mAP | 80.07 ± 0.42 | 79.39 ± 1.06 | 81.51 ± 0.26 |
| CALM delta=0.1: realised inconsistency % | 8.14 ± 0.10 | 8.28 ± 0.03 | 4.16 ± 0.34 |
| CALM delta=0.1: trials violating delta % | 2.67 ± 0.58 | 5.67 ± 2.52 | 0.00 ± 0.00 |
| CALM delta=0.1: gain vs frontier | -4.47 ± 0.49 | -4.41 ± 0.89 | 0.01 ± 0.04 |
| CALM delta=0.2: GFLOPs | 1.52 ± 0.06 | 1.27 ± 0.10 | 0.72 ± 0.00 |
| CALM delta=0.2: mAP | 71.40 ± 0.45 | 69.33 ± 1.81 | 81.48 ± 0.26 |
| CALM delta=0.2: realised inconsistency % | 17.45 ± 0.02 | 17.62 ± 0.08 | 4.14 ± 0.31 |
| CALM delta=0.2: trials violating delta % | 2.33 ± 1.53 | 2.33 ± 2.08 | 0.00 ± 0.00 |
| CALM delta=0.2: gain vs frontier | -9.15 ± 1.29 | -7.48 ± 1.38 | -0.02 ± 0.05 |
