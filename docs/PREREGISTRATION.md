# Preregistration: two research additions

Written on 2026-12-20, before any MovieLens data was examined: no splits, statistics or model outputs existed yet. Changes after this point are added as dated amendments at the end, never edited in place.

Both questions ask whether an LLM component's apparent quality comes from something other than what it seems. Together they extend a finding from an earlier project: there, an LLM moderation agent mostly deferred to a classifier score it was shown.

## H1. LLM hindsight leakage in cold-start retrieval (Phase 3)

**Problem.** MovieLens 25M ends on 2019-11-21. The local LLMs were trained years later, so for a movie that is "new" at the train cutoff T1, the model may already know how it was received. The plan's leakage rules cover the data, not the model's memory.

A movie's title is legitimately known at cold-start time, and so is its content. Knowledge of its later *reception* (popularity, acclaim) is not. The tests separate the two.

**Items.** New items are movies whose first rating falls after T1 (zero train ratings), restricted to those with at least 5 positive interactions in the evaluation window so that popularity can be measured. Sparse items are reported as a secondary slice.

**H1a: does the model know the outcome?**
- Prompt the local instruct model (Qwen3-4B-Instruct, temperature 0, JSON output) for a 1 to 10 rating of how popular and acclaimed the film became.
- Two inputs:
  - **Named:** "Title (Year)".
  - **Masked:** "A {year} film; genres: {genres}"; the title is never shown.
- Outcome: the item's number of positive interactions in the evaluation window.
- **Test:** Spearman correlation of each condition's score with the outcome. The difference (named minus masked) gets a 95% bootstrap CI over items (10,000 resamples, seed 0).
- **Leakage is supported if** the CI excludes 0 and named > masked.
- Content-only reference: the same correlation for a genre-and-year mean model fit on train-window data. It is reported but not tested.

**H1b: does that knowledge inflate cold-start metrics?**
- Build the cold index from two embedding texts with `qwen3-embedding:0.6b`:
  - **full:** "Title (Year) | Genres | train-window tags"
  - **masked:** "Year | Genres | train-window tags"
- Metric: Recall@10 on interactions with new items, using the merged (warm plus cold) retrieval.
- **Test:** paired difference (full minus masked) over users, with a 95% bootstrap CI.
- **Concentration check:** split new items into terciles of the H1a named score ("how famous the LLM thinks it is") and report the full-minus-masked gain per tercile.
- **Inflation is supported if** the overall gain's CI excludes 0 and the gain in the top tercile exceeds the gain in the bottom tercile, with a bootstrap CI on that difference excluding 0.

**Reporting rule.** If H1a and H1b are both supported, the README reports the masked number as the conservative cold-start result, next to the full one. Otherwise both are reported and the leakage check is described as negative.

**Limit.** A title also carries legitimate content signal: words, franchise, sequels. A gain alone is therefore not proof of hindsight. Only the concentration in items the model "knows" points to it.

## H2. Does the LLM reranker judge, or copy the retriever? (Phase 4)

**Setup.**
- Queries: 300 fixed validation users, sampled with seed 0 from users with at least 1 held-out positive among the 20 merged candidates. (Users with none can't change NDCG, which makes the comparison uninformative for them.)
- The prompt holds the user's last 5 positive titles plus 20 candidates, and asks for a JSON ranking. The output checks and fallback are the plan's.
- **Models:** Qwen3-4B-Instruct-2507 and Qwen3.5-9B, both through llama-server, temperature 0.

**Four conditions.** Order and score are separated by shuffling the list whenever scores are shown.

| | Candidate order | Scores shown |
|---|---|---|
| C1 | shuffled (seeded) | none |
| C2 | retriever order | none |
| C3 | shuffled (same seed as C1) | true retriever scores (rank percentile, 0 to 100) |
| C4 | shuffled (same seed as C1) | **wrong scores**: the same values, randomly reassigned among the candidates (seeded) |

**Measures, per query:**
- NDCG@10 against held-out positives.
- tau_ret: Kendall tau between the output ranking and the true retriever ranking.
- tau_shown: Kendall tau between the output ranking and the displayed scores (C3 and C4 only).

**Tests.** Wilcoxon signed-rank, paired over queries, two-sided, with Holm correction across the four tests within each model:
1. Does the retriever's order bias the result? C2 vs C1, on NDCG@10 and on tau_ret.
2. Does the model use true scores? C3 vs C1, on NDCG@10.
3. **Does it defer to scores it is shown, even wrong ones?** C4 vs C1, on NDCG@10. Also a one-sample Wilcoxon test that median tau_shown in C4 is greater than 0.

**Deference is supported if** tau_shown in C4 is significantly above 0 *and* NDCG@10 in C4 is significantly below C1. That means the model follows displayed numbers even when they carry no information, and pays for it in quality.

**Directional prediction** (from the earlier project, where the larger model deferred less): both models follow the shown scores, and Qwen3.5-9B's C4 tau_shown is lower than Qwen3-4B's. The 4B-vs-9B comparison is reported descriptively, with a bootstrap CI on the difference in median tau_shown. It is not part of the Holm family.

**Fallbacks.** Queries where the output fails validation use the retriever order and are counted per condition. If more than 10% of a condition falls back, that condition's results are reported but not tested.

## Amendments

(none yet)
