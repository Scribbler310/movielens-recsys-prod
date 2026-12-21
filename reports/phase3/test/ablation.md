| Model | seeds | users | Recall@10 (all) | Recall@10 warm | Recall@10 new | Recall@50 | NDCG@10 | Tail R@10 | New-item R@10 | Sparse-item R@10 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warm_tt_genome_s0 | 1 | 17,910 | 0.1744 [0.1716, 0.1774] | 0.0822 | 0.2193 | 0.2502 | 0.1809 | 0.0015 | 0.0003 | n/a | 0.0504 |
| content_tower_alone | 1 | 17,910 | 0.1721 [0.1692, 0.1750] | 0.0832 | 0.2157 | 0.2483 | 0.1772 | 0.0002 | 0.0000 | 0.0001 | 0.0236 |
| zeroshot_w0.92 | 1 | 17,910 | 0.1598 [0.1572, 0.1626] | 0.0755 | 0.2009 | 0.1674 | 0.1718 | 0.0020 | 0.0014 | 0.0009 | 0.0609 |
| content_w0.92 | 1 | 17,910 | 0.1597 [0.1571, 0.1625] | 0.0754 | 0.2008 | 0.1674 | 0.1718 | 0.0016 | 0.0007 | 0.0008 | 0.0523 |
| trending_w0.92 | 1 | 17,910 | 0.1675 [0.1648, 0.1702] | 0.0857 | 0.2073 | 0.1982 | 0.1762 | 0.0385 | 0.0714 | 0.0192 | 0.0481 |
| zeroshot_w1 | 1 | 17,910 | 0.0983 [0.0963, 0.1002] | 0.0491 | 0.1224 | 0.1541 | 0.1114 | 0.0042 | 0.0053 | 0.0045 | 0.0724 |
| content_w1 | 1 | 17,910 | 0.0981 [0.0962, 0.1000] | 0.0492 | 0.1220 | 0.1542 | 0.1112 | 0.0025 | 0.0031 | 0.0024 | 0.0508 |
| trending_w1 | 1 | 17,910 | 0.1255 [0.1234, 0.1276] | 0.0848 | 0.1455 | 0.1865 | 0.1354 | 0.1252 | 0.2218 | 0.1123 | 0.0355 |

Paired differences in Recall@10 (A minus B), users scored by both, 95% bootstrap CI:

Seed-level test: Welch t-test on per-seed mean Recall@10 (only when both have 2+ seeds). The user bootstrap ignores training noise between seeds; the seed test includes it.

| A | B | users | mean diff | 95% CI (users) | seed means A | seed means B | seed-level p |
|---|---|---|---|---|---|---|---|
| trending_w0.92 | warm_tt_genome_s0 | 17,910 | -0.0069 | [-0.0077, -0.0062] | 0.1675 | 0.1744 | n/a |
| zeroshot_w0.92 | warm_tt_genome_s0 | 17,910 | -0.0146 | [-0.0152, -0.0140] | 0.1598 | 0.1744 | n/a |
