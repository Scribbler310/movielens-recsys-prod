# Reranker position-bias audit

Model: qwen3-4b-instruct-2507-Q8_0. 50 fixed validation queries x 3 seeded shuffles of the 20 candidates (150 outputs, 0 fallbacks). Method: `src/rerank/reranker_bias.py`.

![audit](figures/reranker_audit.png)

| Measure | Value |
|---|---|
| Pairwise Kendall tau across shuffles (mean / median) | 0.210 / 0.200 |
| Pairwise Spearman rho across shuffles (mean / median) | 0.282 / 0.287 |
| NDCG@10, mean over all outputs | 0.1571 |
| NDCG@10 by shuffle | 0.1607, 0.1537, 0.1570 |
| NDCG@10 within-query SD across shuffles (mean) | 0.0463 |
| Input position 1 ranked first | 18.7% (chance 5%, binomial p = 1.73e-09) |

Kendall tau of 1 means the input order made no difference; 0 means the two rankings are unrelated.

## Robustness: outputs that needed no tail repair

The Amendment 3 tail repair appends missing candidates in displayed order, which on its own would push late input positions down. On the 113 outputs that needed no repair: input position 1 is ranked first in 18.6% (binomial p = 1.91e-07), and input position and mean output rank have Spearman rho = 0.79. The position effect is not an artifact of the repair.
