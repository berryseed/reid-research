# nosd vs sp_mixed: hierarchical bootstrap (seeds, then query identities)

A (3 seeds): runs2/iter1_test/sp_mixed_s0.npz, runs2/iter1_test/sp_mixed_s1.npz, runs2/iter1_test/sp_mixed_s2.npz

B (3 seeds): runs3/test/i3_nosd_s0.npz, runs3/test/i3_nosd_s1.npz, runs3/test/i3_nosd_s2.npz

3368 queries of 750 identities; 10000 replicates; 95 % percentile interval.

| budget | sp_mixed mAP | nosd mAP | B − A | 95 % interval | P(B − A ≤ 0) | verdict | comb. / paired ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 83.95 | 83.74 | -0.21 | [-0.58, +0.16] | 0.877 | tie (interval contains 0) | 1.1 / 0.9 |
| 224x112_d12 | 83.91 | 83.56 | -0.34 | [-0.71, +0.02] | 0.968 | tie (interval contains 0) | 1.8 / 1.5 |
| 192x96_d12 | 83.60 | 83.10 | -0.50 | [-0.86, -0.14] | 0.996 | B lower | 3.0 / 2.3 |
| 160x80_d12 | 83.01 | 82.26 | -0.76 | [-1.16, -0.36] | 1.000 | B lower | 3.4 / 2.4 |
| 128x64_d12 | 81.50 | 79.89 | -1.60 | [-2.04, -1.17] | 1.000 | B lower | 6.6 / 6.9 |
| m11_d12 | 82.37 | 81.11 | -1.27 | [-1.75, -0.80] | 1.000 | B lower | 4.3 / 3.7 |
