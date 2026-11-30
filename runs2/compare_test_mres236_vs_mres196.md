# Test mAP, mres236 vs mres196 (3 seeds, paired by seed order)

Files A: runs2/final_test/final_mres196_s0.npz, runs2/final_test/final_mres196_s1.npz, runs2/final_test/final_mres196_s2.npz

Files B: runs2/final_test/final_mres236_s0.npz, runs2/final_test/final_mres236_s1.npz, runs2/final_test/final_mres236_s2.npz

| budget | mres196 | mres236 | B - A | comb. | paired | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 82.47 ± 0.17 | 82.69 ± 0.22 | +0.22 | 0.8 | 0.8 | tie |
| 224x112_d12 | 82.43 ± 0.18 | 82.67 ± 0.21 | +0.24 | 0.9 | 1.1 | tie |
| 192x96_d12 | 82.25 ± 0.17 | 82.51 ± 0.21 | +0.26 | 1.0 | 1.0 | tie |
| 160x80_d12 | 81.61 ± 0.20 | 81.85 ± 0.13 | +0.24 | 1.0 | 1.0 | tie |
| 128x64_d12 | 80.02 ± 0.25 | 80.44 ± 0.09 | +0.42 | 1.6 | 1.4 | tie |
| m11_d12 | 78.71 ± 0.40 | 79.00 ± 0.32 | +0.29 | 0.6 | 2.5 | borderline |
