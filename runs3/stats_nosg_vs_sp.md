# nosg vs sp_mixed: hierarchical bootstrap (seeds, then query identities)

A (3 seeds): runs2/iter1_test/sp_mixed_s0.npz, runs2/iter1_test/sp_mixed_s1.npz, runs2/iter1_test/sp_mixed_s2.npz

B (3 seeds): runs3/test/i3_nosg_s0.npz, runs3/test/i3_nosg_s1.npz, runs3/test/i3_nosg_s2.npz

3368 queries of 750 identities; 10000 replicates; 95 % percentile interval.

| budget | sp_mixed mAP | nosg mAP | B − A | 95 % interval | P(B − A ≤ 0) | verdict | comb. / paired ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 83.95 | 82.34 | -1.61 | [-2.02, -1.22] | 1.000 | B lower | 8.0 / 65.0 |
| 224x112_d12 | 83.91 | 82.38 | -1.52 | [-1.93, -1.12] | 1.000 | B lower | 6.6 / 55.8 |
| 192x96_d12 | 83.60 | 82.07 | -1.54 | [-1.93, -1.14] | 1.000 | B lower | 8.4 / 57.7 |
| 160x80_d12 | 83.01 | 81.62 | -1.40 | [-1.82, -0.98] | 1.000 | B lower | 6.0 / 16.3 |
| 128x64_d12 | 81.50 | 80.28 | -1.22 | [-1.64, -0.79] | 1.000 | B lower | 5.0 / 10.0 |
| m11_d12 | 82.37 | 80.76 | -1.62 | [-2.09, -1.14] | 1.000 | B lower | 5.1 / 8.6 |
