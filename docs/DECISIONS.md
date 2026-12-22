# Decisions

Each entry: what was chosen, why, and what was rejected. Dates are when sources were checked.

## Phase 0: environment

### D0.1 Training runs natively on Windows, on the GPU

- **Choice:** PyTorch `2.15.0+rocm10.2.0` from AMD's wheel index (`https://stable.repo.amd.com/rocm/whl-next/`, checked 2026-12-20), Python 3.12, in `.venv`. It is the newest Windows build on that index.
- **Why:** it already works on this machine (the RX 9070 XT, gfx1201, shows up through `torch.cuda`), and a check run measured 25.6 TFLOPS FP32 plus a working in-batch softmax step (`scripts/check_gpu.py`).
- **Rejected:** WSL2 Ubuntu with ROCm. The plan assumed WSL2, but no Linux distribution is installed (only Docker Desktop's internal one). AMD's ROCm 7.2.1 WSL matrix does list the RX 9070 XT, but that would be a second GPU stack to install and debug, for no gain.
- **Fallback:** if the GPU fails, the same code runs on CPU with `--sample`.

### D0.2 Spark runs in a Docker container

- **Choice:** `deploy/Dockerfile.spark` (python 3.12.16 slim on Debian trixie, pinned by digest; OpenJDK 21; PySpark 4.3.0, released 2026-10-30). `compose.yaml` bind-mounts the repo at `/work`, so Parquet written by Spark lands in `data/` and is read natively on Windows by pyarrow and PyTorch.
- **Why:** Spark on native Windows needs `winutils.exe` and `hadoop.dll` to write Parquet. Those are unofficial binaries that must match Spark's bundled Hadoop version exactly. The container needs neither, CI runs the same Linux setup, and anyone can reproduce it with one `docker compose build`.
- **Rejected:** native Windows with winutils (unofficial binaries), and WSL2 (see D0.1).
- **Limits:** Docker Desktop's VM has 16 GB, so the container gets `mem_limit: 14g` and the Spark driver 10 GB (`SPARK_DRIVER_MEMORY`). MovieLens 25M is about 650 MB as CSV, which fits easily.
- **Deviation from the plan:** the plan named a `Dockerfile.trainer`. Training stays native (D0.1), so the container holds Spark only and is named for that. It installs only the `spark` dependency group (no torch): image 1.86 GB.

### D0.3 uv with a lockfile, and one pip-installed wheel

- **Choice:** `pyproject.toml` plus `uv.lock` (uv 0.14.0, installed inside `.venv`, so nothing outside the project changes). On Windows, torch comes from AMD's index; on Linux (CI, containers), it comes from the PyTorch CPU index. Both indexes are `explicit`, so no other package can come from them.
- **Why the AMD runtime packages are listed as direct dependencies:** uv routes only direct dependencies to an explicit index. AMD's index also hosts its own numpy, jinja2 and others, so making it non-explicit could quietly swap in AMD builds.
- **Workarounds (see TROUBLESHOOTING T1 to T3):** `triton` is overridden to Linux-only, and `rocm-sdk-core` is installed by pip because uv rejects its wheel. `scripts/setup-venv.sh` does all of this in one command.

### D0.4 pandas 2.3.3, not 3.x

- **Why:** PySpark 4.3.0 warns "PySpark does not yet fully support pandas >= 3.0.0". pandas 2.3.3 is the newest 2.x (PyPI, 2026-12-20). The same pin is used everywhere, so Spark-side and PyTorch-side code behave the same.

### D0.5 Pinned versions (checked on PyPI 2026-12-20)

torch 2.15.0 (ROCm on Windows, CPU on Linux), pyspark 4.3.0, numpy 2.5.5, pandas 2.3.3, pyarrow 26.0.1, scipy 1.18.1, faiss-cpu 1.16.1, mlflow 3.18.2, pydantic 2.14.4, pyyaml 6.0.5, fastapi 0.168.3, uvicorn 0.58.0, prometheus-client 0.27.0, httpx 0.29.0, pytest 9.2.0, ruff 0.17.8, uv 0.14.0. Java: OpenJDK 21 in the container (Spark 4.x supports 17 and 21). Prefect, Evidently and kind are deferred to the Stretch tier, as the plan says.

### D0.6 What was taken from the research brief

The brief's arXiv citations were checked against the arXiv API on 2026-12-20, and all nine exist with matching titles (2507.09331, 2611.26249, 2602.19339, 2604.27599, 2608.03091, 2611.40864, 2402.17152, 2508.02929, 2608.10257, 2511.18261). Its production gain figures come from a secondary news summary and are not repeated in this repo.

- **Adopted:**
  - Full-catalog Recall and NDCG with already-rated items masked, never sampled negatives (Krichene and Rendle 2020).
  - SplitLight-style split checks (arXiv:2602.19339): no shared (user, item, timestamp) tuples, calendar span of each split, exact cold-item share.
  - Multiple seeds for the two-tower ablation.
  - A genome missingness indicator, because the genome covers only part of the catalog.
  - Rank-percentile merge of warm and cold candidates, following EFR (arXiv:2611.26249).
  - Reranker consistency metrics (Kendall tau, Spearman rho, top-10 agreement) as in InvariRank (arXiv:2604.27599) and Bito et al. (arXiv:2608.03091).
  - Shut down llama-server during GPU training, so the two don't share 16 GB of VRAM.
- **Stretch, only if on schedule:** gSASRec (`asash/gSASRec-pytorch`, pure PyTorch) as a sequential baseline.
- **Not adopted:** Semantic IDs, HSTU Triton kernels, TorchRec and RL post-training. They are CUDA-bound or outside the time budget.
- **Kept from the plan instead of the brief:** llama.cpp uses the serving project's ROCm build (b13468), which is already measured on this card, instead of switching to Vulkan.

### D0.7 Research additions adopted (user decision, 2026-12-20)

Both ideas are adopted, with hypotheses, tests and decision rules fixed in [PREREGISTRATION.md](PREREGISTRATION.md) before any data was examined:

1. **H1, LLM hindsight leakage in cold-start** (Phase 3).
2. **H2, reranker deference** (Phase 4), with wrong displayed scores as the key condition.

A quick search found related work (memorization of MovieLens by LLMs, position bias in listwise rerankers) but nothing that isolates either question.

## Phase 1: data pipeline

### D1.1 Dataset and license

- **What:** MovieLens 25M from GroupLens, verified against the published MD5 (DATA.md).
- **License consequence:** the license forbids redistribution, so no rows are committed, including samples. Tests run on `tests/synthetic.py`, which writes the same CSV format and deliberately contains late tags, movies first rated after t1, and users seen only in val or test.

### D1.2 Cutoffs: t1 = 2016-07-01, t2 = 2018-01-01

- **How chosen:** the exact 80% and 90% timestamp quantiles fell at 2016-06-25 and 2018-01-03, and I rounded them to month starts.
- **Result:** 80.1% / 9.8% / 10.0% of ratings. Validation covers 548 days and test 689 days, ending at the dataset's last day.
- **Span check:** both spans are sensible. Because the cut is by count, the test window is about 25% longer than validation, which SplitLight warns about. That is acceptable here and recorded.

### D1.3 Positives and cohorts

- **Positives:** rating >= 4.0 (configurable).
- **User cohorts**, defined from train only:
  - **warm:** at least 5 train positives
  - **light:** some train ratings but fewer than 5 positives
  - **new:** no train ratings
- The plan named only warm and new. "Light" users (with some train history) are a separate group so that "new" means truly no history. They hold only 0.2 to 0.3% of positives.
- **Item cohorts:**
  - **new:** no train ratings
  - **sparse:** fewer than 20 train ratings
  - **established:** everything else

### D1.4 Tag genome is a static attribute, with a caveat

- **What it is:** the genome has no timestamps and was generated on 2019-11-21, after both cutoffs. Its relevance scores were computed from tags, ratings and reviews that partly postdate the cutoffs.
- **How it's used:**
  - It's stored once (`processed/genome`, 1,128 floats per movie), with a `has_genome` flag on every item for missingness.
  - The ablation table reports results with and without genome features, as the plan says.
- **Coverage:** 22% of the catalog, but 97 to 98% of evaluation positives, since the genome covers popular movies.

### D1.5 Features at two cutoffs

- **t1 features** (train window) are used for training and tuning against validation.
- **t2 features** (train plus validation) are used for the final test run.
- This is the standard refit-before-test protocol. Each table is built only from rows before its cutoff, including tags (`top_tags_max_ts < cutoff` is tested).
- `pop_q` is each item's share of positives in the window: the sampling probability the logQ correction needs.

### D1.6 Finding for Phase 2: evaluation is dominated by new users

- **The numbers:** 86% of val positives and 90% of test positives come from users with no train ratings. Under a global time split, most MovieLens users are active for a short period, so they never appear in train.
- **Consequences:**
  - ALS can score only the warm cohort, which holds 10 to 13% of positives.
  - The history-based user tower (no user-ID embedding) is required, not optional.
  - The evaluation protocol for new users must be explicit. For each user, use their window positives up to a prediction point as history and predict the rest.
- The exact protocol is proposed at the start of Phase 2, before any model is trained.

### D1.7 Sample mode

- `--sample` keeps users with `xxhash64(userId) mod 100 < 4`, with all of their ratings and tags, so histories stay intact.
- It produces about 1.01M ratings with the same cohort proportions. Movies, links and the genome stay whole.

### D1.8 Streaming: replayed MovieLens events through Kafka into online features (user request, 2026-12-20)

- **Source:**
  - No public stream of movie ratings exists, so the producer (`src/streaming/producer.py`) replays the real validation and test events (4,971,786) in event-time order.
  - Modes: event-time speed-up (virtual time), a fixed rate, or as fast as possible.
  - `--synthetic N` generates virtual events (items drawn by train popularity, ratings by the train distribution, fresh user ids) for volume beyond MovieLens. The user said virtual events were acceptable.
- **Broker:** Apache Kafka 4.4.0 in KRaft mode (one node, no ZooKeeper; image pinned by digest, checked 2026-12-20). Topic `ratings`, 12 partitions, keyed by userId, so each user's events stay in order.
  - The producer is idempotent, with acks=all and zstd compression.
  - Kafka is the industry default, which matters for a portfolio. Redpanda would also work.
- **Processing:** Spark Structured Streaming in the existing Spark image. It adds the Spark 4.3.0 Kafka connector and kafka-clients 3.9.2, each jar checked against Maven's SHA-1. It runs three queries on one source:
  - **raw:** Parquet sink.
  - **history:** each user's newest 50 positives, in Redis.
  - **trending:** positives per movie in 24 h windows that slide every 6 h, with a 2 h watermark and a RocksDB state store.
- **Online store:** Redis 8.8.6.
  - Writes are idempotent (fixed-score ZADD, overwrite of full window counts, a max script for last-seen time). Spark checkpoints track Kafka offsets. So a crash and restart produce the same Redis state.
  - The crash test proves this: 0 mismatches against batch features for all 30,915 users.
- **Why it matters for this project:** 86 to 90% of evaluated users have no training history (D1.6). In production their recommendations would depend on activity seen seconds ago. The Redis history is what the Phase 5 API will feed to the history-based user tower.
- **Consistency:** `src/streaming/parity.py` checks the stream against the batch pipeline. It compares the committed raw events and every user's Redis history.
- **Measured** (24-core CPU, local mode, all three queries; `reports/streaming/`):

  | Test | Result |
  |---|---|
  | Producer, max rate | 418k to 438k events/s, 0 delivery errors |
  | Job throughput, real backlog | 92,498 events/s (4.97M events in 53.8 s) |
  | Job throughput, synthetic | 94,178 events/s (5M events in 53.1 s) |
  | Produce-to-Redis latency at 2,000 events/s | p50 2.15 s, p95 3.42 s |
  | Produce-to-Redis latency at 10,000 events/s | p50 1.89 s, p95 3.11 s |

  The latency includes the 2-second trigger interval (an event waits about 1 s on average for its batch to start). A shorter trigger or Spark's real-time mode would cut it, at some throughput cost.
- **Not adopted:** Flink. It's a second engine to learn and run, while Spark Structured Streaming covers these needs with the same code style as the batch jobs.

## Phase 2: baselines and two-tower

### D2.1 Evaluation protocol: half-and-half per user (user decision, 2026-12-20)

- **Eligible users:** those with at least 2 positives in the evaluation window.
- **History and targets:** sort each user's window positives by (time, movieId). The first n // 2 are history and the rest are targets. The prediction time τ is the time of the last history positive.
- **What the model sees:** the user's newest positives up to τ, at most 50, which can include training-window positives. Warm users therefore also get their older history.
- **Candidates:** every movie that existed at τ (rated by anyone at or before τ), minus movies the user had already rated by τ.
- **Dropped targets:** movies that didn't exist yet at τ are dropped and counted (T21): 1.8% of validation targets.
- **Size:** validation has 17,209 users (12,516 new), test has 17,910 (14,174 new).
- **Alternative rejected:** next-item prediction at every step. It's closer to live use but about 10 times more expensive to evaluate. The streaming path (D1.8) covers the live case.

### D2.2 Metrics

- **What's computed:** full-catalog Recall@10 and @50 (hits / min(K, |targets|)), NDCG@10, Coverage@10, Recall@10 on long-tail targets (outside the top 20% of rated movies by training ratings), and Recall@10 on new-item targets.
- **Slices:** warm and new users.
- **Confidence intervals:** percentile bootstrap over users. Multi-seed families are averaged per user before bootstrapping.
- **Model comparisons:** paired per-user differences with bootstrap CIs (`src/models/report.py`).

### D2.3 ALS with fold-in

- **Setup:** Spark MLlib implicit ALS on training positives.
- **Plain ALS** can only score users it saw in training, using factors frozen at the cutoff.
- **Fold-in:** one least-squares step computes each user's factor from the same history the two-tower model sees, with item factors fixed. Regularization is scaled by the user's count, as in Spark's implicit update. This lets ALS serve new users and use recent activity, so it's the fair comparison. The plan expected "n/a" for new users; fold-in replaces that.
- **Grid on validation** (fold-in Recall@10):

  | Rank | α | Recall@10 |
  |---|---|---|
  | 64 | 20 | 0.185 |
  | 64 | 5 | 0.195 |
  | 64 | 60 | 0.169 |
  | 128 | 20 | 0.196 |
  | 128 | 60 (reg 0.1) | 0.179 |
  | **128** | **5** | **0.203 (best)** |
  | 128 | 10 | 0.201 |

  Lower confidence weight α is better. Training takes 39 s at rank 64 and 132 s at rank 128.

### D2.4 Two-tower loss implementation (corrected logQ, arXiv:2507.09331)

- **Sources:** implemented from the paper (Appendix B) and checked against the authors' code (`github.com/NonameUntitled/logq`, `train_in_batch_logq_new.py`).
- **Choices matching the authors:**
  - **In-batch negatives:** the batch's unique positives, deduplicated.
  - **Accidental hits:** negatives equal to the row's own positive are masked by item id.
  - **Positive-dependent proposal:** Q′(d) = count(d) / (N − count(p)).
  - **The positive** is not in the denominator.
  - **Weight:** w = stopgrad(1 − P), with n counted after masking.
- **Standard logQ:** the positive is uncorrected and in the denominator (the paper's Sec. 3.2 form, and the authors' "old" file).
- **Deviation:** the towers output unit vectors, so logits are cosine divided by a temperature (0.05). The authors use raw dot products with no temperature.
- **Not used:** the authors' academic runs mix uniform and in-batch negatives. The plan specifies in-batch only, so only in-batch negatives are used.
- **Tests:** `tests/test_logq.py` checks all three losses against hand computation and checks the corrected loss against a direct transcription of the authors' code.

### D2.5 Two-tower tuning on validation (standard logQ, seed 0)

- **Baseline result:** temperature 0.05, dim 128, lr 1e-3, 4 epochs gives Recall@10 0.176.
- **Sweep:** temperature 0.02 / 0.1 / 0.2 gave 0.176 / 0.174 / 0.157. Dim 256 gave 0.175, lr 3e-3 gave 0.172, and 8 epochs gave 0.178.
- **Reading:** a plateau that hyperparameters can't move points to the architecture.
- **Without logQ:** the model degrades every epoch (monitor Recall@10 went 0.107, 0.086, 0.079, 0.075). It learns to suppress popular movies (T25).

### D2.6 Validation ablation and frozen test configuration

- **Architecture:** shared item embeddings in the user tower scored 0.179, recency pooling 0.178, both 0.178 (single seed, within each other's CIs). I kept shared embeddings: top score and the simplest of the three.
- **Ablation:** 3 seeds per two-tower variant. Full table in `reports/phase2/val/ablation.md`. Recall@10:

  | Model | Recall@10 |
  |---|---|
  | popularity | 0.097 |
  | recent popularity | 0.137 |
  | ALS fold-in | **0.203** |
  | two-tower, no logQ | 0.073 |
  | two-tower, standard logQ | 0.179 |
  | two-tower, corrected logQ | 0.177 |
  | two-tower, standard logQ + genome | 0.183 |

- **Two significance tests.**
  - **Paired user bootstrap:** treats the trained models as fixed and asks only about user sampling.
  - **Welch t-test on per-seed means:** includes training noise.
  - **Where they disagree:** corrected minus standard is −0.0022, significant by the user bootstrap but p = 0.25 at seed level. Seed spreads (about ±0.002) are as large as the gap, so the two losses are **not distinguishable** here. That matches the paper, which reports its gains mainly with mixed (uniform plus in-batch) negatives.
  - **Other comparisons:** the genome adds +0.004 (seed-level p = 0.044, 3 seeds: weak but consistent). No logQ versus standard is −0.106 (unambiguous).
- **ALS fold-in versus the best two-tower:** +0.020 for ALS. ALS has zero long-tail recall, though (T28), and zero new-item recall, because new movies have no factors. The genome two-tower gets 0.012 and 0.026 on those.
- **Frozen for test:** loss variants as above, shared embeddings, temperature 0.05, dim 128, hidden 256, lr 1e-3, 4 epochs, batch 4096. ALS rank 128, α 5, reg 0.05, 12 iterations. Test training data runs through t2 (train plus the validation window). Test is run once (`scripts/phase2_test_eval.sh`), with no changes after seeing the results.

### D2.7 Test results (one run, configurations frozen from validation)

All models were refit on data before t2 and scored on 17,910 test users. Full table: `reports/phase2/test/ablation.md`.

| Model | Recall@10 | Warm | New | Tail R@10 | New-item R@10 |
|---|---|---|---|---|---|
| popularity | 0.100 | 0.046 | 0.127 | 0 | 0 |
| recent popularity | 0.134 | 0.095 | 0.154 | 0.080 | 0.060 |
| ALS (trained factors, 5,916 known users) | 0.091 | 0.091 | n/a | 0 | 0 |
| **ALS fold-in** | **0.195** | 0.094 | 0.244 | 0 | 0 |
| two-tower, no logQ (3 seeds) | 0.071 | 0.018 | 0.097 | 0.011 | 0 |
| two-tower, standard logQ (3 seeds) | 0.172 | 0.083 | 0.216 | 0.002 | 0 |
| two-tower, corrected logQ (3 seeds) | 0.171 | 0.082 | 0.215 | 0.002 | 0 |
| two-tower, standard logQ + genome (3 seeds) | 0.179 | 0.088 | 0.223 | 0.002 | 0.0004 |

**Paired comparisons (Recall@10):**

| Comparison | Mean difference | Seed-level p |
|---|---|---|
| corrected minus standard | −0.0012 (user CI [−0.0019, −0.0003]) | 0.36 |
| standard minus no logQ | +0.102 | < 0.001 |
| genome minus standard | +0.006 (user CI [+0.005, +0.007]) | 0.13 |
| ALS fold-in minus genome two-tower | +0.016 (CI [+0.014, +0.019]) | |

**Conclusions.**
1. **logQ correction is essential** for in-batch training: +0.10 Recall@10. Without it, the model learns to avoid popular movies.
2. **Corrected logQ doesn't beat standard logQ** in this setup (in-batch negatives only, cosine logits with a temperature), on both validation and test. The paper's larger gains come with mixed negatives, which the plan didn't specify. A follow-up could test corrected logQ with mixed negatives.
3. **ALS fold-in is the best retriever** on overall recall, ahead by 0.016 on test.
4. **ALS fold-in never recommends long-tail or new movies** (T28). Fixing that is the job of Phase 3's content-based cold tower.
5. **The genome gives a small, consistent gain** in overall recall (+0.004 on validation, +0.006 on test).

**Open observation:** new-item recall for the genome model fell from 0.026 (validation) to 0.0004 (test), although 83% of new-item test targets have genome vectors. Not yet explained. It's carried into Phase 3, where cold-start retrieval is the focus.

## Phase 3: LLM embeddings and cold-start retrieval

Written before any Phase 3 retrieval result existed (2026-12-20). The selection rules in D3.4 are fixed here, so the cold weight and cold tower can't be chosen by looking at test numbers, or by trying rules on validation until one looks good.

### D3.1 Item text and embedding model

- **Text:** `"Title (Year) | Genres | top tags"`, as in the plan. Tags are the 10 most-used tags applied **before the split's cutoff** (t1 for val, t2 for test), after the mojibake repair (T30).
- **Embedding model:** local `qwen3-embedding:0.6b` through Ollama, 1024-d, L2-normalized. It was already installed, and it's the model named in PREREGISTRATION H1b.
- **Masked variant (H1b):** `"Year | Genres | top tags"`; the title is never shown.
- **Consequence:** new items have no tags before the cutoff by definition, so their text is only title, year and genres (masked: year and genres). That's the honest cold-start information.
- **Determinism:** identical text gives bit-identical vectors whether embedded alone or in a batch, so vectors are cached by text hash and the run is resumable (T31).

### D3.2 Two cold towers, chosen on validation

- **(a) Zero-shot content similarity.**
  - User vector: the normalized mean of the LLM vectors of the user's history (the same up-to-50 positives as the two-tower model).
  - Item score: cosine with each cold item's LLM vector.
  - No training, so it can't learn popularity.
- **(b) Trained content tower.** The Phase 2 two-tower with the item-ID embedding replaced by a learned linear projection of the frozen LLM vector. The user tower pools the same projected vectors.
  - Trained on warm interactions with standard logQ, the Phase 2 configuration.
  - It can score any movie with text, including new ones.
  - This follows the plan's brief (a content tower trained on warm items, unit-normalized outputs) and adds the "two-tower + LLM embeddings" ablation row.

### D3.3 Pools and rank-percentile merge

- **Warm list:** the best Phase 2 two-tower (standard logQ + genome, seed 0) over all available items. This is the "warm-only" baseline, identical to its Phase 2 row.
- **Cold list:** the cold tower over **cold items**, those with fewer than 20 training ratings (new plus sparse, the plan's definitions).
- **Merge:** per user, after the usual masking (seen items, items not yet available at τ), take the top K = 100 from each list.
  - Percentile p = 1 − rank/K, with rank counted from 0.
  - Merged score: max(p_warm, w · p_cold). A tie goes to the warm item.
  - Raw scores are never compared across models (the plan's requirement), because their scales are unrelated.
  - A cold item outranks warm rank r only when w · (1 − r_cold/K) > 1 − r/K. So w must be close to 1 for cold items to reach the top 10.
- **Weight grid:** w ∈ {0, 0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98, 1.0}.

### D3.4 Selection rule (fixed in advance)

- **On validation:** for each cold tower, choose w to **maximize new-item Recall@10 subject to overall Recall@10 ≥ 98% of warm-only**.
- **Cold tower:** the one with the higher new-item Recall@10 at its chosen w. If they're within 0.002, the zero-shot tower wins (simpler, and it can't leak popularity through training).
- **Test:** the chosen tower and w are applied once.
- **Reported metrics:**
  - Recall@10 on interactions with **new** items and with **sparse** items, for warm-only versus merged (plan 3.4).
  - Overall Recall@10, NDCG@10 and long-tail Recall@10.
  - The full w curve on validation.

### D3.5 H1 runs as preregistered

H1a and H1b follow docs/PREREGISTRATION.md exactly, on the validation split (new items relative to t1). Any deviation is added there as a dated amendment, never edited in.

### D3.6 Validation results and the D3.4 selection

- **Warm model:** two-tower with genome, seed 0. Overall Recall@10 0.1848, new-item Recall@10 0.0244, sparse-item Recall@10 0.0006.
- **Rule outcome:** the D3.4 constraint requires overall Recall@10 ≥ 0.1811 (98% of warm-only).

| Cold tower | Best new-item R@10 meeting the constraint | At w = 0.92 (one cold slot): overall / new-item | At w = 1.0: overall / new-item |
|---|---|---|---|
| (a) zero-shot | 0.0244 (w ≤ 0.90, no merge) | 0.169 / 0.023 | 0.103 / 0.016 |
| (b) content tower | 0.0244 (w ≤ 0.90, no merge) | 0.169 / 0.023 | 0.104 / 0.027 |

- **Selected: w = 0 for both, so the merged system is the warm model.** Both towers tie at 0.0244, and the tie rule picks zero-shot, which makes no difference at w = 0.
- **Why the merge can't help:**
  - With K = 100, cold movies first enter the top 10 at w = 0.92, and they enter at slot 10. Any injection costs at least that slot.
  - Both LLM towers' best cold movie is worth less than the warm model's tenth. Injecting it lowers overall recall by 8.5%, and new-item recall doesn't improve until w ≥ 0.94.
- **Diagnosis** (1,000 validation users, zero-shot cold top 10 versus actual new-movie targets):

  | | Cold top 10 | Actual new-movie targets |
  |---|---|---|
  | Median release year | 2007 | 2016 |
  | Released 2015 or later | 19% | 87% |
  | Median positives in the validation window | 0 | 525 |

  The cold pool is 48,404 movies, 27,732 of them new. Text similarity favours obscure movies that read like the user's history, but the "cold" movies people actually watch are recent releases that are already popular.
- **The content tower alone, as a full retriever:** overall Recall@10 0.172, nearly the ID model's 0.179 with no item IDs at all. But its new-item Recall@10 is 0.0002: it almost never ranks a new movie in the top 10.

### D3.7 Exploratory: a trending cold list (not pre-specified, chosen after D3.6)

- **Motivation:** recent popularity (Phase 2) has new-item Recall@10 of 0.081, three times anything LLM-based.
- **Two extra cold lists** through the same merge:
  - **trending:** cold movies ranked by positives in the 30 days strictly before each user's τ. That's known at τ, and it's what the streaming job keeps in Redis (D1.8).
  - **trending_content:** each user's top 200 trending cold movies, re-ordered by the content tower.

| Cold list | w = 0.92: overall / new-item / long-tail R@10 | w = 1.0: overall / new-item |
|---|---|---|
| warm only (w = 0) | 0.185 / 0.024 / 0.011 | |
| trending | 0.178 / **0.099** / 0.050 | 0.134 / 0.245 |
| trending_content | 0.175 / 0.078 / 0.037 | 0.116 / 0.089 |

- **Results:**
  - One trending slot multiplies new-item recall by 4 and long-tail recall by 4.6, for −3.8% overall. That's still outside the 98% rule, so it isn't "selected", but it's far better than the LLM towers.
  - Re-ordering trending candidates by LLM content makes things **worse**, so in this data the LLM content signal doesn't personalize even among movies that are trending.
- **Reading:** in MovieLens, demand for new movies follows what's popular right now, not what a movie is about.

### D3.8 H1 results (validation; PREREGISTRATION H1, Amendment 1)

**H1a: the LLM knows how new movies were received. Supported.**
- **Setup:** 688 new movies with at least 5 positives in the validation window; Qwen3-4B-Instruct-2507 Q8_0, temperature 0; 0 invalid outputs.

| Score | Spearman with positives in the window |
|---|---|
| named ("Title (Year)") | **0.446** |
| masked ("A {year} film; genres: ...") | 0.107 |
| genre-and-year model fit on train-window items (reference) | −0.006 |

- **Difference:** named minus masked = **+0.340, 95% CI [0.247, 0.430]**.
- **Sparse movies (secondary, 775):** +0.100, CI [0.002, 0.200].
- **Meaning:** genre and year carry almost no popularity signal. The title lets the model recall how a 2016 to 2018 film was actually received, which is information that didn't exist at the cutoff.

**H1b (amended): the title inflates cold-start retrieval, and only on famous movies. Supported.**
- **Metric:** Recall@10 on new-movie targets, 6,604 users.

| Retrieval | Full text | Masked text | Difference [95% CI] | Gain by named-score tercile (bottom / middle / top) |
|---|---|---|---|---|
| **Primary:** zero-shot, w = 1 | 0.0158 | 0.0139 | +0.0018 [+0.0009, +0.0029] | 0.000 / −0.0005 / **+0.0021** |
| Secondary: content tower, w = 1 | 0.0270 | 0.0134 | +0.0136 [+0.0112, +0.0160] | +0.0014 / 0.000 / **+0.0165** |
| Pre-registered w = 0 | identical lists | | 0 by construction | |

- **Primary test:** top-minus-bottom tercile gain is +0.0021 [+0.0010, +0.0034]. Both conditions are met, so inflation is supported.
- **Content tower:** training on titles **doubles** its new-movie recall, and the whole gain is on movies the LLM rates as famous (named score 6 to 10).
- **Limit, as preregistered:** titles also carry legitimate content (franchise, sequel). That this gain sits entirely in the "famous" tercile, with none in the bottom tercile, points to remembered reception.

**Reporting rule applied:** H1a and H1b are both supported, so the README reports the masked-text cold-start numbers as the conservative result, next to the full-text ones.

### D3.9 Test results (run once, configs frozen from validation)

- **Full tables:** `reports/phase3/{val,test}/ablation.md`.
- **Warm model** (genome two-tower, seed 0, refit through t2): overall Recall@10 0.174, new-item 0.0003, long-tail 0.002.

| Test | Overall R@10 | New-item R@10 | Long-tail R@10 |
|---|---|---|---|
| warm only (= the D3.4-selected system, w = 0) | 0.174 | 0.0003 | 0.002 |
| content tower alone (no item IDs) | 0.172 | 0.0000 | 0.0002 |
| + zero-shot LLM tower, w = 0.92 | 0.160 | 0.0014 | 0.002 |
| + content LLM tower, w = 0.92 | 0.160 | 0.0007 | 0.002 |
| + trending (exploratory), w = 0.92 | 0.168 | **0.071** | **0.039** |
| + trending (exploratory), w = 1.0 | 0.126 | 0.222 | 0.125 |

**Conclusions, holding on both validation and test:**
1. **The LLM cold towers don't improve cold-start retrieval in this setup.** Under the pre-fixed rule the merge selects w = 0. Forcing one cold slot costs about 8% of overall recall for almost no new-movie gain.
2. **What finds new movies people watch is time-local popularity**, known at τ and maintained by the streaming job: about 0.07 to 0.10 new-item Recall@10 for −4% overall. LLM content doesn't even help re-order trending candidates.
3. **The LLM's memory of reception leaks into cold-start retrieval (H1, D3.8).** Using titles doubles the content tower's new-movie recall, all of it on movies the LLM rates as famous. A cold-start evaluation that embeds titles with a post-2019 LLM overstates real cold-start ability.
4. **The content tower is a strong retriever for warm movies** (0.172 against the ID model's 0.174 on test) with no item-ID table, which matters for serving: every movie with text gets a vector. It just doesn't solve cold start here.

## Phase 4: LLM reranker, position-bias audit and the H2 deference test

Everything in this phase ran on validation users only. Models: Qwen3-4B-Instruct-2507 Q8_0 and Qwen3.5-9B Q4_K_M, both served by the vendored llama-server on the GPU (ROCm), temperature 0, seed 0, thinking off.

### D4.1 Reranker design

- **Candidates:** the top 20 from the Phase 2 warm model (`tt_genome_s0`) after masking seen items, cached per split (`candidates20.parquet`). The D3.4 rule chose no cold merge, so the warm list is the merged list.
- **Prompt:** the user's 5 most recent positives, then the 20 candidates as "[movieId] Title (Year), genres". It asks for a JSON array of all 20 with `movie_id`, `rank` and a reason of at most 8 words.
- **Output constraint:** llama-server `json_schema` response format, with `movie_id` restricted to the 20 candidate IDs and exactly 20 items.
- **Validation:** the plan's strict rule, plus the Amendment 3 tail repair (T35). Both are reported.
- **Why listwise with a schema:** one call per user keeps latency predictable, and the schema removes parse failures. It can't remove duplicates (T35).

### D4.2 Two runs repeated because of the CPU fallback (T34)

- llama-server had silently run on the CPU (T34) during the first H1a run. Fixing it took the reranker from 46 s to 6.8 s per request.
- **H1a re-run on the GPU** (`--tag _gpu`, separate cache and report):

| H1a, validation | CPU run | GPU run |
|---|---|---|
| New movies: Spearman with title / masked | 0.446 / 0.107 | 0.447 / 0.105 |
| Difference, named minus masked | +0.340 | +0.343 |
| Sparse movies: difference | +0.100 | +0.092 |

- 95.5% of the 2,926 individual scores are identical between the runs. The rest differ by floating-point rounding between backends (T36). H1a's conclusion is unchanged, and the committed numbers stay the CPU run's.

### D4.3 Does the reranker improve ranking? (plan evaluation, 500 validation users)

| 500 users, NDCG@10 | Retriever | Reranker | Difference (95% CI) |
|---|---|---|---|
| Strict rule (23% fall back to retriever order) | 0.1930 | 0.1906 | −0.0024 [−0.0118, 0.0072] |
| Tail-repaired rule (0.2% fall back) | 0.1930 | 0.1890 | −0.0039 [−0.0145, 0.0070] |

- Recall@10 moves from 0.183 to 0.176 (strict) or 0.175 (repaired); both CIs contain 0.
- Latency with 4 concurrent requests: p50 8.9 s, p95 9.7 s per user.
- **Decision:** the zero-shot reranker adds about 9 s per request and no measurable quality. Phase 5 keeps it behind a `use_reranker` flag, off by default, with a timeout that falls back to retriever order.

### D4.4 Position-bias audit (`reports/reranker_audit.md`)

50 fixed validation users, each candidate list shuffled with 3 seeds (150 outputs, 0 fallbacks, 37 tail-repaired).

- **The order shown changes the ranking a lot.** Agreement between two shuffles of the same list: Kendall tau mean 0.21, median 0.20 (1 would mean order doesn't matter).
- **Primacy:** the first candidate shown is ranked first 18.7% of the time against 5% by chance (binomial p = 1.7e-9).
- **Late positions sink:** mean output rank rises from about 8 to 9 for positions 3 to 8 to 14.2 for position 20.
- **Robustness:** the tail repair appends missing items in displayed order, which on its own would push late positions down. On the 113 unrepaired outputs the effect is the same: position 1 first in 18.6% (p = 1.9e-7), Spearman 0.79 between input position and mean output rank.
- NDCG@10 varies by about 0.046 (SD) across shuffles of the same user, as large as the effects D4.3 tried to detect.

### D4.5 H2 results (PREREGISTRATION H2, Amendments 2 and 3)

300 validation users with at least one held-out positive in their top 20. Fallbacks were at most 0.33% in every condition, so all conditions were tested.

| Holm-adjusted p, Wilcoxon signed-rank | Qwen3-4B | Qwen3.5-9B |
|---|---|---|
| C2 vs C1, NDCG@10 (retriever order shown) | +0.010, p = 0.064 | +0.013, p = 0.099 |
| C3 vs C1, NDCG@10 (true scores shown) | +0.014, p = 0.064 | +0.006, p = 0.20 |
| C4 vs C1, NDCG@10 (wrong scores shown) | **−0.019, p = 0.028** | **−0.027, p = 0.0002** |
| C4 tau with the shown scores > 0 (median) | **0.33, p < 1e-47** | **0.44, p < 1e-47** |
| C2 vs C1, tau with retriever order (own p, Holm over 5) | +0.18, p < 1e-34 | +0.12, p < 1e-22 |

Mean NDCG@10 per condition, C1 / C2 / C3 / C4: 4B 0.233 / 0.243 / 0.247 / 0.214; 9B 0.249 / 0.262 / 0.256 / 0.222.

- **Deference is supported for both models.** Shown wrong scores, each model orders its list to follow them (tau 0.33 and 0.44) and loses NDCG compared with no scores at all.
- **True scores don't help significantly**, and neither does seeing the retriever's order, although both models drift toward that order (tau_ret +0.18 and +0.12).
- So the models follow displayed numbers and displayed order without judging them: they gain little when the numbers are right and lose when they're wrong.

### D4.6 The directional prediction failed: the 9B defers more

- Prediction (from the moderation project): the 9B's C4 tau_shown is lower than the 4B's.
- Result: median tau_shown 0.44 (9B) vs 0.33 (4B), difference +0.12, paired bootstrap 95% CI [0.07, 0.15]. The 9B follows wrong scores **more**, and its NDCG loss in C4 is larger.
- This is reported descriptively, as preregistered (not part of the Holm family).
- **Possible reasons (not tested):** in the moderation project the score came from a tool the agent could weigh against the post it was reading. Here the score sits next to each movie in the prompt and the task, ranking 20 items for a stranger, gives the model little evidence of its own. A model that follows instructions more closely may treat a displayed score as part of the instructions. The two settings differ in task, prompt and model quantization, so "bigger models defer less" doesn't carry over from one to the other.

### D4.7 What Phase 4 means for the system

1. The zero-shot LLM reranker doesn't improve this retriever, is strongly position-biased, and follows any scores it is shown. It stays optional and off by default (D4.3).
2. If a reranker is used, don't show it retriever scores: they can only make it worse when the retriever is wrong, and they didn't measurably help when it was right.
3. Any LLM reranker evaluation should shuffle candidates and report variance across shuffles; a single ordering can move NDCG@10 by about 0.05 per user (D4.4).

## Phase 5: serving

### D5.1 What the API serves (user's choice, 2026-12-22)

- **Options put to the user:** ALS fold-in plus a trending slot; the two-tower plus a trending slot; both behind a flag.
- **Chosen:** ALS fold-in plus one trending slot (recommended). ALS fold-in is the best test-set retriever (Recall@10 0.195 vs 0.172 for the two-tower, D2.7), and fold-in serves users without training history from their Redis history.
- **Trending slot:** the last of the k positions goes to the most trending movie in the latest Redis window with at most 19 train positives (new or sparse, D3.3), not seen by the user and not already picked. ALS cannot score such movies; time-local popularity found them in Phase 3 (new-item Recall@10 0.071, D3.7). Fixed in the last position for simplicity; its position was not tuned.
- **Fallbacks:** no usable history -> recent popularity (latest trending window), then all-time popularity. Redis down -> the same, marked degraded. Reranker failure -> ALS order (D4.3).
- **Model versioning:** MLflow registry, model `movielens-als`, alias `production`; the API container gets the bundle by exporting the alias. The image never contains MovieLens-derived data (license).

### D5.2 Results

- **Parity:** served Recall@10 on all 17,910 test users = 0.195, identical to the offline result.
- **Latency (reranker off, 4 workers):** p95 5.2 ms for one user at a time; 635 requests/s at p95 26.6 ms with 8 concurrent users. Default BLAS threading cut throughput as concurrency rose (T39).
- **Reranker on:** about 7.2 s per request with llama-server on the GPU; falls back to ALS order in 19 ms when the server is down.

### D5.3 Known limits

- The served ALS model was trained on positives before 2018-01-01 (the test split), the newest model the protocol allows to be evaluated. A production version would retrain on all data on a schedule and move the alias only after the parity and offline checks pass; that loop is not automated.
- The GET path was exercised with Redis filled from batch data (`seed_redis.py`) rather than a live Kafka replay running at the same time.
- The trending slot's effect on online behaviour cannot be measured offline; its Phase 3 evidence is new-item Recall@10.
- Latency above 8 concurrent users was limited by the test client or Docker Desktop's port forwarding, not established for the API itself.
