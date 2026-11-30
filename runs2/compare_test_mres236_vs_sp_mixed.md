# Test mAP, mres236 vs sp_mixed (3 seeds, paired by seed order)

Files A: runs2/iter1_test/sp_mixed_s0.npz, runs2/iter1_test/sp_mixed_s1.npz, runs2/iter1_test/sp_mixed_s2.npz

Files B: runs2/final_test/final_mres236_s0.npz, runs2/final_test/final_mres236_s1.npz, runs2/final_test/final_mres236_s2.npz

| budget | sp_mixed | mres236 | B - A | comb. | paired | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 83.95 ± 0.15 | 82.69 ± 0.22 | -1.26 | 4.7 | 3.5 | clear |
| 224x112_d12 | 83.91 ± 0.16 | 82.67 ± 0.21 | -1.24 | 4.6 | 3.3 | clear |
| 192x96_d12 | 83.60 ± 0.14 | 82.51 ± 0.21 | -1.09 | 4.3 | 3.4 | clear |
| 160x80_d12 | 83.01 ± 0.15 | 81.85 ± 0.13 | -1.16 | 5.7 | 4.2 | clear |
| 128x64_d12 | 81.50 ± 0.22 | 80.44 ± 0.09 | -1.05 | 4.4 | 3.5 | clear |
| m11_d12 | 82.37 ± 0.27 | 79.00 ± 0.32 | -3.38 | 8.1 | 25.9 | clear |
