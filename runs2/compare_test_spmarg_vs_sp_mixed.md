# Test mAP, spmarg vs sp_mixed (3 seeds, paired by seed order)

Files A: runs2/iter1_test/sp_mixed_s0.npz, runs2/iter1_test/sp_mixed_s1.npz, runs2/iter1_test/sp_mixed_s2.npz

Files B: runs2/final_test/final_spmarg_s0.npz, runs2/final_test/final_spmarg_s1.npz, runs2/final_test/final_spmarg_s2.npz

| budget | sp_mixed | spmarg | B - A | comb. | paired | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 83.95 ± 0.15 | 84.41 ± 0.23 | +0.46 | 1.7 | 2.0 | borderline |
| 224x112_d12 | 83.91 ± 0.16 | 84.28 ± 0.26 | +0.37 | 1.2 | 1.6 | tie |
| 192x96_d12 | 83.60 ± 0.14 | 83.86 ± 0.21 | +0.26 | 1.0 | 1.0 | tie |
| 160x80_d12 | 83.01 ± 0.15 | 83.28 ± 0.23 | +0.26 | 1.0 | 1.1 | tie |
| 128x64_d12 | 81.50 ± 0.22 | 81.65 ± 0.13 | +0.15 | 0.6 | 0.6 | tie |
| m11_d12 | 82.37 ± 0.27 | 82.50 ± 0.22 | +0.12 | 0.3 | 0.8 | tie |
