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
