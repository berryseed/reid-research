# alignonly vs base: hierarchical bootstrap (seeds, then query identities)

A (3 seeds): runs2/iter1_test/base_s0.npz, runs2/iter1_test/base_s1.npz, runs2/iter1_test/base_s2.npz

B (3 seeds): runs3/test/i3_alignonly_s0.npz, runs3/test/i3_alignonly_s1.npz, runs3/test/i3_alignonly_s2.npz

3368 queries of 750 identities; 10000 replicates; 95 % percentile interval.

| budget | base mAP | alignonly mAP | B − A | 95 % interval | P(B − A ≤ 0) | verdict | comb. / paired ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 84.45 | 84.75 | +0.29 | [-0.25, +0.91] | 0.159 | tie (interval contains 0) | 0.6 / 0.5 |
| 224x112_d12 | 83.67 | 84.61 | +0.94 | [+0.36, +1.56] | 0.001 | B higher | 1.8 / 1.4 |
| 192x96_d12 | 81.38 | 84.26 | +2.88 | [+2.31, +3.47] | 0.000 | B higher | 7.2 / 5.5 |
| 160x80_d12 | 75.82 | 83.49 | +7.67 | [+6.89, +8.46] | 0.000 | B higher | 16.5 / 12.9 |
| 128x64_d12 | 60.13 | 81.47 | +21.33 | [+18.64, +23.91] | 0.000 | B higher | 7.9 / 7.6 |
| m11_d12 | 77.42 | 82.61 | +5.19 | [+3.96, +6.70] | 0.000 | B higher | 3.7 / 3.4 |
