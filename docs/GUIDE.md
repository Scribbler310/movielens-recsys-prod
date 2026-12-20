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
