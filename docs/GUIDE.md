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
- Next: Phase 1 (download MovieLens 25M, ingest to Parquet, time-based splits, leakage tests), after review.
