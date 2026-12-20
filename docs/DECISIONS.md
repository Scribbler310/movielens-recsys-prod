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

### D0.7 Proposed research additions (waiting for the user's decision)

1. **LLM hindsight leakage in cold-start.** The LLM was trained years after MovieLens ends (2019), so embedding a "new" movie's title may encode how the film was later received. Test: title vs. title-masked embeddings, plus a recognized vs. unrecognized split.
2. **Reranker deference.** Four conditions: shuffled, retriever order, true scores shown, and deliberately wrong scores shown. A quality drop under wrong scores separates copying from judgment.

A quick search found related work but nothing that isolates either question. Neither is adopted until the user decides.
