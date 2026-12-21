| Model | seeds | users | Recall@10 (all) | Recall@10 warm | Recall@10 new | Recall@50 | NDCG@10 | Tail R@10 | New-item R@10 | Sparse-item R@10 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warm_tt_genome_s0 | 1 | 17,209 | 0.1848 [0.1819, 0.1879] | 0.1015 | 0.2156 | 0.2688 | 0.1913 | 0.0108 | 0.0244 | n/a | 0.0559 |
| content_tower_alone | 1 | 17,209 | 0.1724 [0.1695, 0.1754] | 0.0838 | 0.2049 | 0.2550 | 0.1777 | 0.0001 | 0.0002 | 0.0000 | 0.0270 |
| zeroshot_w0.92 | 1 | 17,209 | 0.1691 [0.1664, 0.1720] | 0.0923 | 0.1975 | 0.1797 | 0.1816 | 0.0111 | 0.0225 | 0.0028 | 0.0689 |
| content_w0.92 | 1 | 17,209 | 0.1691 [0.1664, 0.1720] | 0.0925 | 0.1974 | 0.1816 | 0.1816 | 0.0106 | 0.0232 | 0.0008 | 0.0576 |
| trending_w0.92 | 1 | 17,209 | 0.1778 [0.1751, 0.1807] | 0.1065 | 0.2041 | 0.2127 | 0.1867 | 0.0499 | 0.0985 | 0.0131 | 0.0534 |
| zeroshot_w1 | 1 | 17,209 | 0.1032 [0.1013, 0.1052] | 0.0570 | 0.1202 | 0.1655 | 0.1173 | 0.0085 | 0.0158 | 0.0039 | 0.0833 |
| content_w1 | 1 | 17,209 | 0.1041 [0.1022, 0.1060] | 0.0585 | 0.1209 | 0.1676 | 0.1180 | 0.0137 | 0.0270 | 0.0040 | 0.0544 |
| trending_w1 | 1 | 17,209 | 0.1340 [0.1318, 0.1363] | 0.1023 | 0.1457 | 0.2008 | 0.1450 | 0.1408 | 0.2447 | 0.1109 | 0.0394 |

Paired differences in Recall@10 (A minus B), users scored by both, 95% bootstrap CI:

Seed-level test: Welch t-test on per-seed mean Recall@10 (only when both have 2+ seeds). The user bootstrap ignores training noise between seeds; the seed test includes it.

| A | B | users | mean diff | 95% CI (users) | seed means A | seed means B | seed-level p |
|---|---|---|---|---|---|---|---|
| trending_w0.92 | warm_tt_genome_s0 | 17,209 | -0.0070 | [-0.0078, -0.0062] | 0.1778 | 0.1848 | n/a |
| zeroshot_w0.92 | warm_tt_genome_s0 | 17,209 | -0.0157 | [-0.0163, -0.0151] | 0.1691 | 0.1848 | n/a |
