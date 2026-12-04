# alignonly vs base_e216: hierarchical bootstrap (seeds, then query identities)

A (3 seeds): runs2/iter1_test/base_e216_s0.npz, runs2/iter1_test/base_e216_s1.npz, runs2/iter1_test/base_e216_s2.npz

B (3 seeds): runs3/test/i3_alignonly_s0.npz, runs3/test/i3_alignonly_s1.npz, runs3/test/i3_alignonly_s2.npz

3368 queries of 750 identities; 10000 replicates; 95 % percentile interval.

| budget | base_e216 mAP | alignonly mAP | B − A | 95 % interval | P(B − A ≤ 0) | verdict | comb. / paired ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 85.11 | 84.75 | -0.37 | [-0.76, +0.02] | 0.970 | tie (interval contains 0) | 1.7 / 3.3 |
| 224x112_d12 | 84.28 | 84.61 | +0.33 | [-0.09, +0.74] | 0.056 | tie (interval contains 0) | 1.4 / 2.3 |
| 192x96_d12 | 82.06 | 84.26 | +2.20 | [+1.70, +2.72] | 0.000 | B higher | 8.5 / 44.3 |
| 160x80_d12 | 75.72 | 83.49 | +7.76 | [+6.92, +8.61] | 0.000 | B higher | 14.4 / 11.4 |
| 128x64_d12 | 57.45 | 81.47 | +24.01 | [+21.44, +26.35] | 0.000 | B higher | 10.2 / 9.5 |
| m11_d12 | 78.97 | 82.61 | +3.64 | [+3.11, +4.18] | 0.000 | B higher | 18.6 / 15.7 |
