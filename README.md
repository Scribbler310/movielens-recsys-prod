# movielens-recsys-prod

A production-style movie recommender on MovieLens 25M: time-based splits with leakage tests, Spark ALS and a two-tower model with corrected logQ, LLM cold-start retrieval, an audited LLM reranker, and MLflow, FastAPI and Docker. It runs locally on an AMD GPU, with no paid services.

Status: Phase 2 (baselines and two-tower retrieval) done. See [docs/GUIDE.md](docs/GUIDE.md) for every step and [docs/DECISIONS.md](docs/DECISIONS.md) for why.

## Setup (Windows, AMD GPU)

```bash
bash scripts/setup-venv.sh          # .venv with GPU PyTorch (AMD ROCm wheel) and all pinned dependencies
docker compose build spark          # Spark 4.3 container for the data pipeline
```

## Data

MovieLens 25M (GroupLens). Its license forbids redistribution, so the data is downloaded by `scripts/download_data.py` and never committed; tests use a synthetic dataset. Details, row counts and the split are in [docs/DATA.md](docs/DATA.md).

**Caveats:** MovieLens 25M ends in November 2019, so the test window (2018-01 to 2019-11) reflects the dataset's last two years. The tag genome has no timestamps and was computed in November 2019, after both split cutoffs, so results are reported with and without genome features.

## Retrieval results (test set, 17,910 users, Recall@10)

| Model | Recall@10 | Long-tail R@10 |
|---|---|---|
| Popularity | 0.100 | 0 |
| Recent popularity (30 days) | 0.134 | 0.080 |
| ALS with fold-in | **0.195** | 0 |
| Two-tower, no logQ | 0.071 | 0.011 |
| Two-tower, standard logQ | 0.172 | 0.002 |
| Two-tower, corrected logQ | 0.171 | 0.002 |
| Two-tower, standard logQ + tag genome | 0.179 | 0.002 |

- **Protocol:** time-split evaluation with half-and-half histories. Two-tower rows average 3 seeds.
- **logQ correction is essential:** it adds +0.10 Recall@10.
- **Corrected logQ (arXiv 2507.09331)** is statistically tied with standard logQ when only in-batch negatives are used.
- **ALS with fold-in** (user factors solved from recent history) is the strongest retriever, but never surfaces long-tail or new movies.

Full ablation, paired tests and reasoning: [docs/DECISIONS.md](docs/DECISIONS.md) D2.1 to D2.7.

## Streaming

Real MovieLens events are replayed through **Kafka**. A **Spark Structured Streaming** job keeps each user's recent positives and trending movies in **Redis**, which the API will read for users with no training history (two thirds of evaluated test users). Crash-tested: after killing and restarting the job, the stream matches the batch pipeline exactly.

| Measured (local, 24-core CPU) | |
|---|---|
| Throughput | about 92,500 events/s |
| Produce-to-Redis latency at 10,000 events/s | p50 1.9 s, p95 3.1 s |

Details: [docs/DECISIONS.md](docs/DECISIONS.md) D1.8. Every error hit while building the project, with how it was found and fixed, is in [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
