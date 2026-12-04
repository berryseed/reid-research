# alignonly vs sp_mixed: hierarchical bootstrap (seeds, then query identities)

A (3 seeds): runs2/iter1_test/sp_mixed_s0.npz, runs2/iter1_test/sp_mixed_s1.npz, runs2/iter1_test/sp_mixed_s2.npz

B (3 seeds): runs3/test/i3_alignonly_s0.npz, runs3/test/i3_alignonly_s1.npz, runs3/test/i3_alignonly_s2.npz

3368 queries of 750 identities; 10000 replicates; 95 % percentile interval.

| budget | sp_mixed mAP | alignonly mAP | B − A | 95 % interval | P(B − A ≤ 0) | verdict | comb. / paired ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 83.95 | 84.75 | +0.80 | [+0.39, +1.19] | 0.000 | B higher | 3.7 / 2.7 |
| 224x112_d12 | 83.91 | 84.61 | +0.70 | [+0.28, +1.12] | 0.001 | B higher | 2.7 / 2.1 |
| 192x96_d12 | 83.60 | 84.26 | +0.66 | [+0.24, +1.06] | 0.001 | B higher | 2.8 / 2.0 |
| 160x80_d12 | 83.01 | 83.49 | +0.47 | [+0.04, +0.88] | 0.016 | B higher | 2.1 / 1.5 |
| 128x64_d12 | 81.50 | 81.47 | -0.03 | [-0.52, +0.44] | 0.548 | tie (interval contains 0) | 0.1 / 0.1 |
| m11_d12 | 82.37 | 82.61 | +0.23 | [-0.27, +0.71] | 0.178 | tie (interval contains 0) | 0.7 / 0.7 |
