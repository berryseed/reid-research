# alignonly vs mres236: hierarchical bootstrap (seeds, then query identities)

A (3 seeds): runs2/final_test/final_mres236_s0.npz, runs2/final_test/final_mres236_s1.npz, runs2/final_test/final_mres236_s2.npz

B (3 seeds): runs3/test/i3_alignonly_s0.npz, runs3/test/i3_alignonly_s1.npz, runs3/test/i3_alignonly_s2.npz

3368 queries of 750 identities; 10000 replicates; 95 % percentile interval.

| budget | mres236 mAP | alignonly mAP | B − A | 95 % interval | P(B − A ≤ 0) | verdict | comb. / paired ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256x128_d12 | 82.69 | 84.75 | +2.06 | [+1.58, +2.56] | 0.000 | B higher | 7.6 / 10.3 |
| 224x112_d12 | 82.67 | 84.61 | +1.94 | [+1.44, +2.44] | 0.000 | B higher | 6.6 / 10.6 |
| 192x96_d12 | 82.51 | 84.26 | +1.75 | [+1.26, +2.25] | 0.000 | B higher | 6.3 / 11.5 |
| 160x80_d12 | 81.85 | 83.49 | +1.63 | [+1.15, +2.12] | 0.000 | B higher | 7.5 / 12.4 |
| 128x64_d12 | 80.44 | 81.47 | +1.02 | [+0.53, +1.52] | 0.000 | B higher | 4.6 / 6.5 |
| m11_d12 | 79.00 | 82.61 | +3.61 | [+3.00, +4.20] | 0.000 | B higher | 10.0 / 11.4 |
