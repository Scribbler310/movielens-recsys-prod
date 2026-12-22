# Build guide

Every command run to build this project, in order, with what it does, why, and how to check it yourself. It's written for someone learning the stack. Design choices are in [DECISIONS.md](DECISIONS.md), and problems and fixes are in [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

Commands run in Git Bash from the repo root unless noted.

## Phase 0: survey and setup

### 0.1 Survey the machine (nothing installed)

**What and why.** Before choosing tools, find out what this machine already has. On an AMD GPU, the PyTorch install that works decides everything downstream.

```bash
python --version; py -0                 # installed Pythons: 3.12 and 3.11
java -version                           # OpenJDK 17 on the host
wsl.exe -l -v                           # only "docker-desktop": no Linux distro for WSL2
docker version --format '{{.Server.Version}}'   # 29.9.3
df -h /c                                # 601 GB free
ls ~/projects/llm-serving-bench/vendor  # llama.cpp b13468, ROCm and Vulkan builds (reused read-only in Phase 3)
curl -s localhost:11434/api/tags        # Ollama models, including qwen3-embedding:0.6b
```

**Result.** Python 3.12 is present, there's no WSL Linux distro, uv isn't installed, Java 17 is present, and Docker is running. The serving project's llama.cpp builds and models are present. The plan assumed WSL2, so this changed the setup: see DECISIONS D0.1 and D0.2.

**Key ideas.**
- **ROCm / HIP:** AMD's GPU computing stack. PyTorch built for ROCm still uses the `torch.cuda` API names, so `torch.cuda.is_available()` returning True means the AMD GPU is usable.
- **gfx1201:** the instruction-set name of the RX 9070 XT. GPU libraries must be built for it.

### 0.2 Create the repo, `.gitignore` first

```bash
mkdir -p ~/projects/movielens-recsys-prod && cd ~/projects/movielens-recsys-prod
git init -b main
# .gitignore: data/, MLflow runs, Parquet, FAISS indices, model weights, .venv, logs, .env
```

**Why first:** so raw data, model files or secrets can never be committed by accident.

**Verify.** `git check-ignore -v data/x.parquet` prints the matching `.gitignore` line.

### 0.3 Python environment: uv, a lockfile, GPU PyTorch

**What and why.** `pyproject.toml` lists the direct dependencies with exact versions (checked 2026-12-20, DECISIONS D0.5). `uv.lock` pins every package underneath them, so the environment can be rebuilt exactly. uv itself is installed inside `.venv`, so nothing outside the project changes.

On Windows, torch comes from AMD's index (the ROCm build for this GPU). On Linux (CI and containers), it comes from the PyTorch CPU index. Getting AMD's packages through uv took three workarounds (TROUBLESHOOTING T1 to T3), so one script does everything:

```bash
bash scripts/setup-venv.sh
```

What the script does:
1. Creates `.venv` with Python 3.12, then installs pip and uv into it.
2. Runs `uv sync --frozen --inexact --group dev --no-install-package rocm-sdk-core`, which installs everything from the lockfile except one AMD wheel that uv rejects.
3. Runs `pip install --no-deps ... rocm-sdk-core==10.2.0`, which installs that one wheel with pip (same version).
4. Runs `scripts/check_gpu.py`.

To re-lock after editing `pyproject.toml`: `PYTHONUTF8=1 .venv/Scripts/uv lock`.

**Verify.** The script ends with:

```
torch 2.15.0+rocm10.2.0
GPU: AMD Radeon RX 9070 XT
FP32 matmul: 25.6 TFLOPS
in-batch softmax step OK, loss 37.509
```

The last line runs one training step shaped like the two-tower model: a 62,423 x 128 item embedding table, a batch of 1,024, and softmax with the other items in the batch as negatives.

**Key ideas.**
- **Lockfile:** a file listing the exact version of every package, including indirect ones, so `uv sync --frozen` reproduces the same environment.
- **Explicit index:** a package index that uv uses only for the packages you name. This stops AMD's index from supplying, say, numpy.

### 0.4 Spark in Docker

**What and why.** Spark processes the 25M ratings: ingest, time-based splits, features and the ALS baseline. On native Windows, Spark needs unofficial `winutils.exe` binaries to write Parquet, so it runs in a Linux container instead (DECISIONS D0.2). The repo is mounted into the container at `/work`, so files Spark writes to `data/` appear on Windows immediately.

Files:
- `deploy/Dockerfile.spark`: Python 3.12 slim (pinned by digest), OpenJDK 21, and only the `spark` dependency group (PySpark 4.3.0 plus the data libraries, no torch). It runs as a non-root user.
- `compose.yaml`: the `spark` service, with the bind mount and memory limits (14 GB for the container, 10 GB for the Spark driver; Docker's VM has 16 GB).
- `scripts/spark_smoke.py`: writes 100,000 rows as Parquet partitioned by year, then reads them back.

```bash
docker compose build spark                                   # about 2 minutes the first time
docker compose run --rm spark python scripts/spark_smoke.py
.venv/Scripts/python -c "import pyarrow.dataset as ds; print(ds.dataset('data/_smoke', partitioning='hive').count_rows())"
```

**Verify.**
- The container prints `spark 4.3.0 java 21.0.13.1 rows 100000`.
- The Windows-side read prints `100000`.
- `ls data/_smoke` shows `year=2015` to `year=2019` folders.
- `docker image ls recsys-spark:dev` shows about 1.86 GB.

**Key ideas.**
- **Partitioned Parquet:** a columnar file format, split into folders by a column (here `year=...`). A query for one year then reads only that folder.
- **Local mode (`local[*]`):** Spark runs on one machine with one worker thread per CPU core. It uses the same API as a cluster, so the code would scale out unchanged.

### 0.5 Phase 0 checkpoint

- Built: the repo, a pinned and locked environment, GPU PyTorch, and Spark in Docker.
- Checked: GPU training step, Spark-to-Windows Parquet round trip, and image size.
- Next: Phase 1.

## Phase 1: data pipeline

The full pipeline runs with one command (about 3 minutes on the full data, under 1 minute with `--sample`):

```bash
bash scripts/run_data_pipeline.sh            # or: --sample
```

The steps below run the same jobs one at a time. Each Spark job runs in the container: `docker compose run --rm spark python -m <module>`.

### 1.1 Download and verify

```bash
.venv/Scripts/python scripts/download_data.py
```

**What and why.** This downloads `ml-25m.zip`, checks it against GroupLens' published MD5, and extracts it to `data/raw/ml-25m/`. Git Bash's curl rejected the server's certificate because Windows lacks its root CA, so the script verifies TLS with Mozilla's CA bundle instead (TROUBLESHOOTING T6). The license forbids redistribution, so none of this is committed (DATA.md).

**Verify.** It prints `md5 6b51fb2759a8657d3bfcbfc42b592ada OK` and the six CSV files with their sizes.

### 1.2 Ingest to Parquet (`src/data/ingest_spark.py`)

```bash
docker compose run --rm spark python -m src.data.ingest_spark
```

**What.** It reads each CSV with an explicit schema (no type guessing) and writes Parquet to `data/full/parquet/`:
- **ratings:** partitioned by year.
- **movies:** release year parsed from the title, and genres split into a list.
- **tags:** normalized to lowercase.
- **links and the genome:** copied as they are.

**Verify.** The printed row counts match the dataset README: 25,000,095 ratings, 1,093,360 tags, 62,423 movies, 15,584,448 genome scores. The run takes about 30 seconds, and the Parquet output is 311 MB for ratings (the CSV is 678 MB).

### 1.3 Choose the time cutoffs, then split (`src/data/splits.py`)

```bash
docker compose run --rm spark python -m src.data.splits --propose   # prints quantiles, writes nothing
# set t1 and t2 in configs/data.yaml
docker compose run --rm spark python -m src.data.splits
```

**What and why.**
- **Cutoffs:** the 80% and 90% timestamp quantiles were 2016-06-25 and 2018-01-03, rounded to t1 = 2016-07-01 and t2 = 2018-01-01 (DECISIONS D1.2).
- **Split:** each rating becomes train, val or test by timestamp alone, so nothing from the future is visible at training time.
- **Labels:** each row is labeled positive (rating >= 4) and gets a user cohort (warm, light or new) and an item cohort (new, sparse or established). Both cohorts are computed from train only.

**Verify.** It prints train 20,028,309, val 2,460,391, test 2,511,395.

**Key idea: global time split.** A random split would let the model learn from ratings made after the ones it's tested on. Real recommenders only ever see the past, so the evaluation should too.

### 1.4 Features (`src/data/features_spark.py`)

```bash
docker compose run --rm spark python -m src.data.features_spark --cutoff t1
docker compose run --rm spark python -m src.data.features_spark --cutoff t2
```

**What.** For each cutoff, using only rows before it:
- **Users:** rating count, positives, mean rating, days since last activity, and the last 50 positive movies (newest first).
- **Items:** every movie in the catalog, including movies never rated yet, with rating count, positives, mean rating, popularity share `pop_q`, first rating time, the 10 most-used tags (tags before the cutoff only), and a `has_genome` flag.
- **Genome:** written once as a 1,128-number vector per movie.

**Why two cutoffs.** t1 features are for training and tuning against validation. t2 features (train plus validation) are for the final test run (D1.5).

**Verify.** At t1: 138,001 users, 34,691 of 62,423 movies with ratings, 21,056 with tags, 13,816 with genome vectors.

### 1.5 Statistics and split audit (`src/data/stats.py`)

```bash
docker compose run --rm spark python -m src.data.stats     # writes reports/data_stats.json
```

**Result** (the full tables are in DATA.md):
- **Who's in the evaluation windows:** 86% of val positives and 90% of test positives come from new users, people with no train ratings.
- **Cold items:** 4.2% of val positives and 11.4% of test positives are on new items.
- **Audit:** 0 duplicate tuples.

The new-user share changes the Phase 2 plan (D1.6).

### 1.6 Leakage tests (`tests/test_no_leakage.py`)

```bash
docker compose run --rm spark python -m pytest -q -p no:cacheprovider                    # synthetic data
docker compose run --rm -e RECSYS_REAL=1 spark python -m pytest -q -p no:cacheprovider   # real data
```

**What.** Eleven tests, each stating the rule it enforces:
- The split boundaries are strict, and every rating lands in exactly one split.
- No tag at or after a cutoff reaches the features.
- User history predates the cutoff.
- Item aggregates equal a direct recomputation, and `pop_q` sums to 1.
- New items have no train ratings.
- Cohorts match the train counts.

**Verify.** 11 passed on both the synthetic and the real data.

**Proof that the tests can fail.** Removing the tag time filter from `features_spark.py` makes both tag tests fail (2 failed, 9 passed). Restoring it makes them pass. A leakage test that can't fail proves nothing.

### 1.7 Phase 1 checkpoint (data)

- **Built:** download with verification, Parquet ingest, time split with cohorts, features at two cutoffs, statistics, and 11 leakage tests. All of it runs on the full data and with `--sample`.
- **Key numbers:** see DATA.md.
- **Next (Phase 2):** first, propose the evaluation protocol for new users (D1.6). Then the popularity and ALS baselines, then the two-tower model.

### 1.8 Streaming: Kafka, Spark Structured Streaming, Redis

**What and why.** A recommender for users with no history has to react to what they did seconds ago. This step replays real MovieLens events through Kafka. A Spark streaming job keeps each user's recent positives, plus trending movies, in Redis, an in-memory key-value store that the API will read in Phase 5. Design and measurements: DECISIONS D1.8.

```bash
docker compose --profile stream up -d kafka redis      # Kafka 4.4 (KRaft) and Redis 8.8, ports on 127.0.0.1
.venv/Scripts/python -m src.streaming.producer --create-topic
.venv/Scripts/python -m src.streaming.producer --splits val test --max-rate      # or --speedup 86400, --rate 2000
docker compose --profile stream run --rm spark python -m src.streaming.online_features --reset --idle-stop 20
.venv/Scripts/python -m src.streaming.parity --splits val test                   # stream == batch?
bash scripts/stream_benchmark.sh throughput
bash scripts/stream_benchmark.sh latency 2000 120
```

**Verify.**
- The producer reports `"delivery_errors": 0`.
- Parity reports `"raw_identical": true`, `"history_mismatches": 0` and `"ok": true`.
- Spot check: `docker exec movielens-recsys-prod-redis-1 redis-cli zrevrange u:112426:pos 0 4` lists that user's newest positives.
- The benchmarks write `reports/streaming/*.json`: about 92k events/s throughput, and p50 latency of about 2 s at 2,000 and 10,000 events/s.

**Crash test.** Start the job detached, `docker kill` it partway through, start it again without `--reset`, then run parity. Result: all 4,971,786 events present, 0 duplicates, all 30,915 user histories exact.

**Key ideas.**
- **Topic, partition, key:** Kafka stores events in a topic split into partitions. Events with the same key go to the same partition and stay in order, so keying by user keeps each user's history ordered.
- **Micro-batch and trigger:** Spark Structured Streaming processes whatever arrived since the last batch, every 2 seconds here.
- **Checkpoint:** Spark records which Kafka offsets each batch covered. After a crash it re-runs the unfinished batch.
- **Idempotent write:** a write that gives the same result if repeated. Re-running a batch therefore can't double-count.
- **Watermark:** how late an event may arrive (here 2 hours of event time) before its window is closed and its state dropped.
- **Exactly once, writers and readers:** Spark's file sink records committed files in `_spark_metadata`. Files from a crashed batch stay on disk, but readers must skip them (TROUBLESHOOTING T15).

**Errors hit in this step:** T10 to T20 in TROUBLESHOOTING.md. T16 (an intermittent `StackOverflowError`) is still open, with full diagnostics in place for its next occurrence.

## Phase 2: baselines and two-tower retrieval

Goal: honest baselines, then a two-tower retriever trained with three in-batch losses (none, standard logQ, corrected logQ), all scored with one evaluation protocol. Reasoning behind each choice: DECISIONS D2.1 to D2.5.

### 2.1 Build the evaluation sets (`src/models/data.py`)

```bash
.venv/Scripts/python -m src.models.data --split val     # cutoff t1, window t1..t2
.venv/Scripts/python -m src.models.data --split test    # cutoff t2, window t2..end
```

**What it does.** For each split it writes `data/<full|sample>/processed/model/<split>/`:
- `items.parquet`: the catalog with training counts, cohorts and the first time anyone rated each movie.
- `train.npz`: training positives as a user-indexed CSR array (pointer, items, timestamps), ready for the GPU.
- `eval.parquet`: one row per evaluated user, with history, targets, seen items and the prediction time τ (half-and-half protocol, D2.1).
- `stats.json`

**Verify.**
- `stats.json` reports 17,209 val users and 17,910 test users. Dropped targets are 1.8% for val and 2.3% for test.
- `.venv/Scripts/python -m pytest -q tests/test_eval_protocol.py` gives 10 passed. The tests check that targets never appear in history or the seen set, every target existed at τ, and every target was rated at or after τ.

### 2.2 Evaluation and tracking (`src/models/eval.py`, `src/models/tracking.py`)

- **Scoring:** every model returns a score for every movie. Scores are cloned, then masked (movies seen, or not yet released at τ), and the top 50 kept.
- **Metrics** (D2.2) are computed per user and bootstrapped.
- **Outputs:** every run logs parameters and metrics to MLflow (`data/mlflow/mlflow.db`) and writes `reports/phase2/<split>/<name>.json` (summary) plus `data/results/<split>/<name>.parquet` (per-user metrics, not committed).

To inspect: `MLFLOW_DISABLE_AGENT_HINT=1 .venv/Scripts/mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db`, then open http://127.0.0.1:5000.

### 2.3 Baselines

```bash
.venv/Scripts/python -m src.models.popularity --split val                        # popularity + recent_popularity
docker compose run --rm spark python -m src.models.als_baseline --split val --rank 128 --alpha 5
.venv/Scripts/python -m src.models.als_eval --split val --tag r128_a5_l0.05      # als + als_foldin
```

- **Recent popularity** counts positives in the 30 days before each user's τ, so it never sees the future.
- **ALS fold-in** solves each user's factor from the same history the two-tower model sees (D2.3). It's the strongest baseline.

### 2.4 Losses (`src/models/losses.py`) and their tests

`inbatch_loss(..., loss_type)` implements none, standard logQ and corrected logQ (D2.4).

**Verify:** `.venv/Scripts/python -m pytest -q tests/test_logq.py` gives 5 passed. The tests compare each loss to a hand computation on a 3-row batch, and compare the corrected loss to a line-by-line transcription of the authors' reference code on a random batch.

### 2.5 Two-tower model (`src/models/two_tower.py`, `configs/train_two_tower.yaml`)

- **User tower:** pools the embeddings of the last 50 positives, then applies an MLP.
- **Item tower:** item embedding, then an MLP, plus the genome vector when `--use-genome true`.
- **Shared embeddings:** with `--shared-emb true`, the user tower pools the item tower's own embeddings, which tested slightly best.
- **Training examples:** every training positive that has at least one earlier positive. Its history is the positives before it.

```bash
.venv/Scripts/python -m src.models.two_tower --loss standard_logq --shared-emb true --seed 0 --name tt_standard_logq_s0
```

Each epoch takes about 25 s on the RX 9070 XT. The log prints a monitor Recall@10 on 3,000 val users after every epoch.

### 2.6 Ablation table (`src/models/report.py`)

```bash
.venv/Scripts/python -m src.models.report --split val \
  --rows popularity=popularity recent=recent_popularity als=als als_foldin=als_foldin \
         tt_none=tt_none tt_std=tt_standard_logq tt_corr=tt_corrected_logq tt_genome=tt_genome \
  --compare tt_corr:tt_std tt_std:tt_none als_foldin:tt_std
```

It writes `reports/phase2/val/ablation.md`. Seeds are averaged per user before bootstrapping. Paired comparisons use per-user differences, which is far more sensitive than comparing two overlapping confidence intervals.

**Errors hit in Phase 2:** T21 to T26 in TROUBLESHOOTING.md.

### 2.7 Final test evaluation (run once)

```bash
bash scripts/phase2_test_eval.sh           # refits every model on data before t2, configs frozen (D2.6)
.venv/Scripts/python -m src.models.report --split test --rows ...   # same arguments as 2.6
```

It takes about 45 minutes. Results are in `reports/phase2/test/ablation.md` and DECISIONS D2.7.

**Verify.**
- `.venv/Scripts/python -m pytest -q` gives 23 passed and 1 skipped. That includes the cohort test from T29, which checks that test "new" users really have no training positives.
- In the test table, plain ALS shows n/a for new users.
- MLflow lists every run under the experiment for its split.

**Phase 2 errors:** T21 to T29. T28 (ALS long-tail recall of exactly zero) turned out to be a real effect, not a bug. T29 fixed the test cohort labels.

## Phase 3: LLM embeddings, cold-start retrieval, and the H1 leakage test

Goal: embed every movie with a local LLM, build a cold tower for movies with little or no history, merge it with the warm two-tower by rank percentile, and test whether the LLM's memory of how films were received inflates cold-start results (H1). Reasoning: DECISIONS D3.1 to D3.8. H1 protocol: PREREGISTRATION (including Amendment 1).

### 3.0 Data fix before embedding: tag mojibake (T30)

```bash
docker compose run --rm spark python -m src.data.ingest_spark --only tags     # repair, then rewrite tags only
docker compose run --rm spark python -m src.data.features_spark --cutoff t1
docker compose run --rm spark python -m src.data.features_spark --cutoff t2
```

**Verify:** `pytest tests/test_text_fix.py` gives 2 passed. Movie 3's top tags show `comedinha de velhinhos engraçada` once.

### 3.1 Embeddings (`src/llm/embeddings.py`)

```bash
ollama list | grep qwen3-embedding        # qwen3-embedding:0.6b must be present (639 MB, already installed)
for s in val test; do for v in full masked; do
  .venv/Scripts/python -m src.llm.embeddings --split $s --variant $v
done; done
```

- **What it does:** builds one text per movie (D3.1), embeds it through Ollama in batches of 32 (T31 explains why not 256), caches each vector by text hash under `data/full/llm/emb_cache/`, and writes `processed/model/<split>/llm_<variant>.npy` (62,423 × 1024, unit vectors) plus the texts used.
- **Time:** about 15 minutes in total. Identical texts are embedded once, and a re-run only embeds what's missing.
- **Verify:**
  - Each run prints `"shape": [62423, 1024]`.
  - `pytest tests/test_llm_text.py` checks that the masked text never contains the title.
  - Look at the texts: `python -c "import pandas as pd; print(pd.read_parquet('data/full/processed/model/val/llm_masked_texts.parquet').text.head())"`.

### 3.2 Cold towers and merge (`src/models/cold.py`, content mode in `src/models/two_tower.py`)

```bash
# (b) content tower: the two-tower with item IDs replaced by a projection of the LLM vector
.venv/Scripts/python -m src.models.two_tower --loss standard_logq --item-features llm --llm-variant full --name tt_content_full_s0
# sweep the cold weight w for each cold list (D3.3); every w is logged as merge_<cold>_<variant>_w<w>
.venv/Scripts/python -m src.models.cold --split val --cold zeroshot --variant full
.venv/Scripts/python -m src.models.cold --split val --cold content  --variant full --content-ckpt tt_content_full_s0
.venv/Scripts/python -m src.models.cold --split val --cold trending --variant full                    # exploratory
.venv/Scripts/python -m src.models.cold --split val --cold trending_content --variant full --content-ckpt tt_content_full_s0
```

- **Verify:**
  - `pytest tests/test_merge.py` gives 5 hand-checked merge cases.
  - At w = 0 every sweep reproduces the warm model exactly (Recall@10 0.1848).
  - Results are in `reports/phase3/val/merge_*.json`.

### 3.3 H1a: does the LLM know how new movies were received? (`src/llm/h1_leakage.py`)

```bash
bash scripts/llm_server.sh start          # llama-server (ROCm) + Qwen3-4B-Instruct Q8_0 from the serving project, port 8091
.venv/Scripts/python -m src.llm.h1_leakage --split val
bash scripts/llm_server.sh stop
```

- **Cost:** 2,926 prompts (2,202 unique), about 25 minutes while the GPU is shared with other jobs. Answers are cached every 200, so an interrupted run resumes.
- **Output:** `reports/phase3/val/h1a.json`, plus per-movie scores and prompts in `data/full/llm/h1a_scores_val.parquet`.
- **Verify:**
  - `invalid_outputs` is 0.
  - Open the per-movie file and compare named and masked scores for films you know.

### 3.4 H1b: does that knowledge inflate cold-start metrics? (`src/llm/h1b_inflation.py`)

```bash
.venv/Scripts/python -m src.models.two_tower --loss standard_logq --item-features llm --llm-variant masked --name tt_content_masked_s0
.venv/Scripts/python -m src.llm.h1b_inflation --split val
```

- **Output:** `reports/phase3/val/h1b.json`, covering the primary (zero-shot, w = 1), secondary (content tower) and pre-registered (w = 0) settings.
- **Verify:** `prereg_selected_w0_identical_lists` is `true`, which confirms why Amendment 1 was needed.

### 3.5 Test runs (once)

```bash
bash scripts/phase3_test_eval.sh
```

**Errors hit in Phase 3:** T30 to T33 in TROUBLESHOOTING.md.

## Phase 4: LLM reranker, position-bias audit and the H2 deference test

Everything here runs on validation users. Why each choice was made, and all results: DECISIONS D4.1 to D4.7.

### 4.0 Start llama-server on the GPU (`scripts/llm_server.sh`, `configs/llm.yaml`)

```bash
bash scripts/llm_server.sh start qwen3_4b     # or qwen35_9b; port 8091
bash scripts/llm_server.sh stop
```

- The script puts the project's ROCm 10.2 DLLs on PATH (the vendored ROCm build lacks hipBLAS and rocBLAS, T34), refuses to start unless `--list-devices` shows `ROCm0`, and logs to `data/llm_server.log`.
- **Check it yourself:** `curl http://127.0.0.1:8091/health` returns ok, and Task Manager shows about 6.6 GB of dedicated GPU memory in use for the 4B model. A request should take about 7 s, not 46 s.
- Models are configured in `configs/llm.yaml`. The 4B GGUF is read from the serving project and the 9B from Ollama's blob store, both read-only.

### 4.1 The reranker on 500 users (`src/rerank/reranker.py`)

```bash
.venv/Scripts/python -m src.rerank.reranker --split val --users 500 --model qwen3_4b
```

- Builds and caches the top-20 candidates, sends one JSON-schema-constrained prompt per user (4 at a time), and caches every answer in `data/full/llm/rerank_cache_<model>.parquet`, so a re-run costs nothing.
- **Output:** `reports/phase4/val/reranker_qwen3_4b.json` with NDCG@10 and Recall@10 for the retriever and the reranker under both validation rules, CIs and latency.
- **Check it yourself:** `strict.fallback_rate` is 0.23 and `repaired.fallback_rate` 0.002; both NDCG CIs contain 0.

### 4.2 Position-bias audit (`src/rerank/reranker_bias.py`)

```bash
.venv/Scripts/python -m src.rerank.reranker_bias --split val --model qwen3_4b
```

- 50 users x 3 seeded shuffles. Writes `reports/phase4/reranker_audit_qwen3_4b.json`, `reports/reranker_audit.md` and `reports/figures/reranker_audit.png`.
- **Check it yourself:** open the chart; the left panel's line should rise towards position 20, and the right panel's median tau should be about 0.20. The `unrepaired_only` block repeats the position numbers without tail-repaired outputs (T37).

### 4.3 H2 deference test (`src/rerank/h2_deference.py`)

```bash
.venv/Scripts/python -m src.rerank.h2_deference --model qwen3_4b      # server running qwen3_4b
.venv/Scripts/python -m src.rerank.h2_deference --model qwen35_9b     # server running qwen35_9b
.venv/Scripts/python -m src.rerank.h2_deference --compare             # no server needed
```

- 300 users x 4 conditions per model (1,200 prompts; on the RX 9070 XT this took about 47 min for the 4B and 55 min for the 9B). Writes `reports/phase4/val/h2_<model>.json`, per-query rows in `data/results/val/h2_<model>.parquet`, and `reports/phase4/val/h2_compare.json`.
- **Check it yourself:** in each `h2_*.json`, every `fallback_rate` is under 0.10, `deference_supported` is true, and `tests.C4_vs_C1_ndcg10.p_holm` is below 0.05. In `h2_compare.json`, `prediction_9b_defers_less` is false.
- `scripts/phase4_run.sh` runs 4.2, 4.3 (both models, switching servers) and the H1a GPU re-run in one go, logging each step to `data/logs_p4_<name>.txt`.

### 4.4 H1a robustness re-run on the GPU

```bash
.venv/Scripts/python -m src.llm.h1_leakage --split val --tag _gpu
```

- Separate cache and report (`reports/phase3/val/h1a_gpu.json`). Compare it with `h1a.json`: the named-minus-masked difference should be about +0.34 in both (D4.2, T36).

### 4.5 Tests

```bash
.venv/Scripts/python -m pytest tests/test_reranker_parse.py tests/test_h2.py -q
```

- Parsing under both rules (rank sorting, fallbacks, tail repair, rank repair), NDCG by hand, the H2 score formula, the four conditions and the Holm correction.

**Errors hit in Phase 4:** T34 to T37 in TROUBLESHOOTING.md.

## Phase 5: serving

Goal: serve recommendations through an API that reads each user's recent activity from Redis, using the best retriever from Phase 2, with the model versioned in MLflow, packaged in Docker and checked in CI. Design and reasoning: DECISIONS D5.1 to D5.3.

### 5.0 What is served

ALS with fold-in, the strongest retriever on the test set (Recall@10 0.195, D2.7), chosen by the user over the two-tower (0.172) on 2026-12-22. Fold-in computes a user's factor from their recent positives on every request, so it serves users with no training history too, which is most users (D1.6). One slot of the top 10 goes to the most trending cold movie from the streaming job's Redis window, because ALS never surfaces new or sparse movies and time-local popularity is what found them in Phase 3 (D3.7). With no usable history the API returns recent popularity. The LLM reranker stays behind a flag, off by default (D4.3).

### 5.1 The reranker protocol as its own module (`src/rerank/protocol.py`)

**What and why.** The API has to send the reranker exactly the prompt, schema and validation that Phase 4 evaluated. Those functions lived in `reranker.py` next to code that imports torch and pandas. They moved unchanged to `protocol.py`, which imports neither; `reranker.py` re-exports them, so the Phase 4 scripts and tests are untouched.

**Verify.** `pytest tests/test_reranker_parse.py` passes, and `h2_deference.py` and `reranker_bias.py` still import. The first version referenced `np` in a type hint after the numpy import was left behind (T40).

### 5.2 The model bundle, the MLflow registry, and a parity check (`src/serving/bundle.py`, `src/serving/parity.py`)

**What and why.** The API reads a plain folder with numpy: ALS item factors (`item_factors.npy`, 62,423 x 128), the catalog (`catalog.json`: movieId, "Title (Year)", genres, train positives) and `meta.json` (alpha, reg, history length, cold threshold, popularity list). `build` writes it from the Phase 2 test-split ALS run (`r128_a5_l0.05`, trained on positives before t2 = 2018-01-01), logs it to MLflow as a pyfunc model `movielens-als` and sets the alias `production` on the new version. `export` downloads whatever version holds an alias, which is how the API gets its model.

```bash
python -m src.serving.bundle build --split test --tag r128_a5_l0.05    # data/serving/r128_a5_l0.05 (34 MB), version 1 -> production
python -m src.serving.bundle export --alias production --out data/serving/current
python -m src.serving.parity                                             # reports/phase5/parity_test.json
```

The bundle contains MovieLens titles and factors learned from MovieLens ratings, so it stays under `data/` (gitignored) and is mounted into the container, never built into the image.

**Parity check.** The API's numpy code, run on all 17,910 test users with the offline protocol's history and exclusions, gives **Recall@10 0.195, identical to the offline ALS fold-in result** (difference 0.0000). Model work per request: p50 3.7 ms, p95 6.0 ms.

**Verify.** `mlflow.pyfunc.load_model("models:/movielens-als@production").predict(...)` returns 10 movieIds per history; a history of three Star Wars films returns Return of the Jedi, Episode I and similar.

**Concepts.**

- **Model registry and aliases:** a registered model has numbered versions; an alias (`production`) points at one. Promoting a new model means moving the alias, and the API side only ever asks for the alias.
- **Parity test:** the served code is a reimplementation (numpy instead of torch), so it has to be shown to give the same answers as the code that was evaluated.

### 5.3 The API (`src/serving/app.py`, `deploy/Dockerfile.api`, `compose.yaml`)

**What and why.**

- `GET /recommend/{user_id}?k=10&use_reranker=false`: history from Redis `u:{id}:pos` (newest first), trending from the latest `trend:{end}` window, both written by the streaming job (1.8).
- `POST /recommend` with `{"history": [...], "k": 10}`: the same with the history in the request.
- `/health` (model, registry version, Redis, reranker) and `/metrics` (requests by strategy, latency, reranker outcomes, Redis errors).
- If Redis fails, the request still succeeds with popularity and `"degraded": true`.
- With `use_reranker=true`, the top 20 ALS candidates go to llama-server with the Phase 4 protocol and a timeout (15 s); on a timeout, an error or an invalid answer the response keeps ALS order and the reason is in `notes`.

The image installs only the `serve` dependency group (numpy, FastAPI, uvicorn, redis, httpx, prometheus-client): no torch, pandas or MLflow. It runs as a non-root user.

```bash
docker compose --profile serve build api
docker compose --profile serve up -d redis api      # API on 127.0.0.1:8010
python -m src.serving.seed_redis                    # test users' histories + a 24 h trending window (see below)
curl -s localhost:8010/health
curl -s "localhost:8010/recommend/3?k=10"
bash scripts/llm_server.sh start qwen3_4b && curl -s "localhost:8010/recommend/3?use_reranker=true"; bash scripts/llm_server.sh stop
```

`seed_redis.py` writes the keys the streaming job would write, from the batch data: each test user's history and the positives of the 24 hours before t2. It saves a full Kafka replay when trying the API; the streaming job itself was tested in 1.8. Port 8000 was taken by another project's cluster on this machine, so the API is on 8010 (T38).

**Result.**

- User 3 (50 positives in Redis): 9 ALS movies (Ghost in the Shell, Inception, Snatch, ...) and the trending slot, Jumanji: Welcome to the Jungle (released December 2017).
- An unknown user: recent popularity (Star Wars: The Last Jedi first).
- Reranker on: about 7.2 s per request, `"reranker ok"`. With llama-server stopped: ALS order in 19 ms, `"reranker fallback_error: ConnectError"`, counted in `/metrics`.

### 5.4 Latency under load (`src/serving/loadtest.py`)

**What and why.** Closed-loop users at 1, 8 and 32 at a time, each sending `GET /recommend/{userId}` for random test users (history from Redis), 2,000 requests per level, reranker off.

| Configuration | 1 user: req/s, p95 | 8 users: req/s, p95 | 32 users: req/s, p95 |
|---|---|---|---|
| 1 worker, default BLAS threads | 127, 17.1 ms | 103, 216 ms | 88, 690 ms |
| 4 workers, `OPENBLAS_NUM_THREADS=1` (kept) | 214, 5.2 ms | **635, 26.6 ms** | 334, 260 ms |
| 8 workers, `OPENBLAS_NUM_THREADS=1` | 220, 5.0 ms | 607, 28.1 ms | 331, 271 ms |

0 errors at every level (`reports/phase5/load*.json`).

- **Throughput fell as concurrency rose** with the defaults: every request's solve started one BLAS thread per core, on top of FastAPI's thread pool (T39). One BLAS thread per request and 4 processes fixed it: 6x the throughput at 8 users.
- **8 workers changed nothing** and used the container's whole 1 GB, so 4 stays. The drop at 32 users is not the API (its CPU stayed low): the likely limit is the single-process load client on Windows or Docker Desktop's port forwarding. Not measured further.

### 5.5 Tests and CI (`tests/test_serving.py`, `.github/workflows/ci.yml`)

```bash
.venv/Scripts/python -m pytest -q          # 52 passed, 1 skipped (Spark tests run in the container)
.venv/Scripts/python -m ruff check . && .venv/Scripts/python -m ruff format --check .
```

- `test_serving.py` (11 tests, synthetic bundle): fold-in equals the implicit-ALS user update, history and unscorable items are never returned, the trending slot holds a cold movie in the last position, popularity fallbacks, Redis history and trending through the API, a Redis outage degrades instead of failing, request validation, the reranker is off by default and reorders when on, and timeout, HTTP error and invalid-answer fallbacks keep ALS order.
- CI on every push: job `test` (uv from the lockfile with CPU torch, ruff, format check, pytest; on Linux 40 pass and 13 skip, the 12 real-data protocol checks and the Spark tests) and job `api` (builds the image, starts it with a synthetic bundle, checks health, both endpoints, the reranker flag without a server, and metrics). Both were run locally in a clean Linux container before the first push. The pre-existing `scripts/spark_smoke.py` was reformatted so the format check passes.

**Errors hit in Phase 5:** T38 to T40 in TROUBLESHOOTING.md.
