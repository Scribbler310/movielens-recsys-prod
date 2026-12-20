# movielens-recsys-prod

A production-style movie recommender on MovieLens 25M: time-based splits with leakage tests, Spark ALS and a two-tower model with corrected logQ, LLM cold-start retrieval, an audited LLM reranker, and MLflow, FastAPI and Docker. It runs locally on an AMD GPU, with no paid services.

Status: Phase 1 (data pipeline and streaming) done. See [docs/GUIDE.md](docs/GUIDE.md) for every step and [docs/DECISIONS.md](docs/DECISIONS.md) for why.

## Setup (Windows, AMD GPU)

```bash
bash scripts/setup-venv.sh          # .venv with GPU PyTorch (AMD ROCm wheel) and all pinned dependencies
docker compose build spark          # Spark 4.3 container for the data pipeline
```

## Data

MovieLens 25M (GroupLens). Its license forbids redistribution, so the data is downloaded by `scripts/download_data.py` and never committed; tests use a synthetic dataset. Details, row counts and the split are in [docs/DATA.md](docs/DATA.md).

**Caveats:** MovieLens 25M ends in November 2019, so the test window (2018-01 to 2019-11) reflects the dataset's last two years. The tag genome has no timestamps and was computed in November 2019, after both split cutoffs, so results are reported with and without genome features.

## Streaming

Real MovieLens events are replayed through **Kafka**. A **Spark Structured Streaming** job keeps each user's recent positives and trending movies in **Redis**, which the API will read for users with no history (86 to 90% of evaluated users). Crash-tested: after killing and restarting the job, the stream matches the batch pipeline exactly.

| Measured (local, 24-core CPU) | |
|---|---|
| Throughput | about 92,500 events/s |
| Produce-to-Redis latency at 10,000 events/s | p50 1.9 s, p95 3.1 s |

Details: [docs/DECISIONS.md](docs/DECISIONS.md) D1.8. Every error hit while building the project, with how it was found and fixed, is in [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
