# Calibrated fixed-budget vs calibrated adaptive policies (label-free top-1 consistency, LTT + HB)

eps = 0.05; 100 identity-disjoint 50/50 calibration/evaluation splits per file; mean over splits, then mean ± std over seeds. Violations % = share of splits whose evaluation-side inconsistency exceeded delta.

| model | delta | fixed GFLOPs | fixed mAP | fixed budget (modal) | fixed viol. % | adaptive GFLOPs | adaptive mAP | adaptive cheap budget (modal) | adaptive viol. % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0.02 | 2.93 ± 0.00 | 84.50 ± 0.52 | 256x128_d12 | 0.00 ± 0.00 | 2.66 ± 0.14 | 83.79 ± 0.56 | 192x96_d12/224x112_d12 | 3.00 ± 1.00 |
| base | 0.05 | 2.01 ± 0.23 | 82.88 ± 1.34 | 192x96_d12/224x112_d12 | 1.33 ± 1.15 | 1.76 ± 0.09 | 81.85 ± 0.67 | 192x96_d12 | 0.67 ± 1.15 |
| base | 0.1 | 1.31 ± 0.11 | 77.12 ± 1.49 | 160x80_d12/m11_d12 | 0.67 ± 1.15 | 1.25 ± 0.10 | 76.98 ± 1.16 | 160x80_d12 | 1.33 ± 2.31 |
| sp_mixed | 0.02 | 2.83 ± 0.08 | 83.90 ± 0.12 | 256x128_d12 | 2.67 ± 1.15 | 1.67 ± 0.01 | 83.22 ± 0.26 | 160x80_d12/m11_d12 | 4.33 ± 1.53 |
| sp_mixed | 0.05 | 1.03 ± 0.10 | 82.70 ± 0.42 | 128x64_d12/160x80_d12 | 2.67 ± 2.31 | 0.85 ± 0.05 | 81.82 ± 0.26 | 128x64_d12 | 1.67 ± 1.53 |
| sp_mixed | 0.1 | 0.72 ± 0.00 | 81.61 ± 0.27 | 128x64_d12 | 0.00 ± 0.00 | 0.72 ± 0.00 | 81.61 ± 0.27 | 128x64_d12 | 0.00 ± 0.00 |
| final_mres236 | 0.02 | 2.79 ± 0.14 | 82.71 ± 0.30 | 256x128_d12 | 0.00 ± 0.00 | 1.70 ± 0.07 | 82.21 ± 0.26 | 160x80_d12 | 4.00 ± 1.00 |
| final_mres236 | 0.05 | 1.39 ± 0.26 | 82.06 ± 0.47 | 160x80_d12/192x96_d12 | 0.33 ± 0.58 | 0.87 ± 0.05 | 80.64 ± 0.18 | 128x64_d12 | 0.67 ± 0.58 |
| final_mres236 | 0.1 | 0.72 ± 0.00 | 80.43 ± 0.10 | 128x64_d12 | 0.00 ± 0.00 | 0.72 ± 0.00 | 80.43 ± 0.10 | 128x64_d12 | 0.00 ± 0.00 |
