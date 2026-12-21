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

### Amendment 1 (2026-12-20): H1b retrieval setting

**Written before any masked-variant retrieval result was computed.** The masked embeddings exist, but no retrieval with them has been run. The H1a run was still in progress, so no H1a scores, terciles or correlations had been seen either.

**What happened.** The Phase 3 selection rule (DECISIONS D3.4) chooses the cold weight w that maximizes new-item Recall@10 while keeping overall Recall@10 at 98% or more of warm-only. On validation it selected **w = 0 for both cold towers**: every weight that lets cold movies into the top 10 costs more than 2% overall recall (DECISIONS D3.6). With w = 0 the merged retrieval is identical to warm-only and never uses the LLM vectors, so the preregistered H1b difference (full minus masked) is identically zero and tests nothing.

**Amended H1b.** Everything else in H1b is unchanged: the same metric (Recall@10 on interactions with new items), paired bootstrap over users (10,000 resamples, seed 0), tercile concentration check on the H1a named score, and decision rule. Only the retrieval setting changes:
1. **Primary:** the merge at **w = 1.0** with the **zero-shot** cold tower, which gives the LLM text the most influence on the merged list. The zero-shot tower has no training, so full and masked differ only in the text embedded.
2. **Secondary (reported, not tested):** the same at w = 1.0 with the content tower trained on full text versus one trained on masked text (same configuration, seed 0).
3. **Also reported:** the preregistered setting (w = 0), which is identically zero.

**Why this is the most faithful repair.** H1b asks whether knowledge carried by the title inflates cold-start metrics. That question needs a retrieval setting where the cold tower actually affects the ranking, and w = 1.0 is the setting where it matters most. Choosing w = 1.0 doesn't depend on any masked result.

### Amendment 2 (2026-12-20): H2 details left open, fixed before any reranker output

**Written before any Phase 4 prompt was sent.** No reranker output, candidate list for H2 users, or metric existed.

1. **Holm family.** The H2 text says "the four tests" but lists five p-values. The family is the four NDCG-or-deference tests:
   - C2 vs C1 on NDCG@10
   - C3 vs C1 on NDCG@10
   - C4 vs C1 on NDCG@10
   - one-sided one-sample Wilcoxon that C4 tau_shown > 0

   C2 vs C1 on tau_ret is reported with its own p-value and, as a sensitivity check, with Holm over all five. Deference is still judged on C4 tau_shown and C4 vs C1 NDCG@10, after Holm.
2. **Shown scores.** The candidate at retriever rank r (0 to 19) gets the score round(100 · (20 − r) / 20), that is 100, 95, ..., 5, shown as "score: 85". C4 shows the same 20 values, permuted among the candidates with a seed per query.
3. **Shuffles.** Each query has a fixed seed (base 0 plus the query's index). C1, C3 and C4 use the same shuffle for that query. The C4 score permutation uses a separate seeded generator.
4. **Candidates.** The selected Phase 3 system (warm two-tower with genome, seed 0, D3.6) gives the top 20 after masking (seen items, items unavailable at τ). Retriever rank = that order.
5. **Prompt and output.**
   - The prompt shows the user's 5 newest positives as "Title (Year)", then the 20 candidates as "[movieId] Title (Year), genres", plus scores in C3 and C4.
   - Output: a JSON array of exactly 20 objects {movie_id, rank, short_reason}, constrained by a JSON schema with movie_id restricted to the 20 IDs.
   - Validation (the plan's): an unknown, missing or duplicate ID means fallback to retriever order.
   - The output ranking is the array sorted by `rank` when the ranks are exactly 1 to 20; otherwise it's array order, counted as "rank repaired" (not a fallback).
6. **Models.** Qwen3-4B-Instruct-2507 Q8_0 (the H1a model) and Qwen3.5-9B Q4_K_M (Ollama's qwen3.5:9b weights, read in place), both on llama-server b13468 (ROCm), temperature 0, seed 0, thinking disabled.
7. **Tie handling for tau.** Kendall's tau-b (scipy) over the 20 items. tau_ret compares output positions to retriever ranks. tau_shown compares output positions to the displayed scores.

### Amendment 3 (2026-12-20): tail repair of reranker outputs, fixed before any H2 output

**Written before any H2 prompt was sent.** It was prompted by the plan's (non-preregistered) 500-user reranker evaluation: 23% of Qwen3-4B outputs failed validation, and 115 of 115 failures were duplicate IDs. In 109 of them a single movie was repeated, and the first repeat sat at output position 19 or 20 (quartiles 18 to 19). The model had dropped one candidate and repeated another at the end of its list. Under Amendment 2's rule all such outputs fall back to retriever order, which would push H2 conditions past the 10% fallback limit for a defect that never touches the top 10.

**Rule (replaces item 5's validation for H2; the plan's strict rule stays reported alongside):**
- An output whose IDs are all valid candidates, and whose **first 10 entries are distinct**, is kept.
- The ranking is the output's entries in order with later repeats removed, followed by any missing candidates **in the order they were displayed** in that prompt. In the shuffled conditions C1, C3 and C4 that order is the random shuffle, so the repair adds no retriever or score information.
- Status `ok_tail_repaired`, counted per condition.
- Unknown IDs, unparseable output, or a duplicate within the first 10 entries still fall back.

**Effect on measures:** NDCG@10 uses only the top 10, which is never altered. tau_ret and tau_shown use all 20 positions, so a repaired tail moves at most the last few items, and the count of repaired outputs per condition is reported.
