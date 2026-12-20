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
