# movielens-recsys-prod

A production-style movie recommender on MovieLens 25M: time-based splits with leakage tests, Spark ALS and a two-tower model with corrected logQ, LLM cold-start retrieval, an audited LLM reranker, and MLflow, FastAPI and Docker. It runs locally on an AMD GPU, with no paid services.

Status: Phase 5 (serving: API, MLflow registry, Docker, CI) done. See [docs/GUIDE.md](docs/GUIDE.md) for every step and [docs/DECISIONS.md](docs/DECISIONS.md) for why.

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

## Cold start and LLM hindsight leakage (Phase 3)

Every movie was embedded with a local LLM (`qwen3-embedding:0.6b`, text "Title (Year) | Genres | tags before the cutoff"). Two cold towers were built: zero-shot text similarity, and a two-tower trained on LLM vectors instead of item IDs. Each was merged with the warm model by rank percentile.

| Test set (17,910 users), one cold slot (w = 0.92) | Overall Recall@10 | New-item Recall@10 |
|---|---|---|
| Warm two-tower only | 0.174 | 0.0003 |
| + LLM cold tower (zero-shot / trained) | 0.160 / 0.160 | 0.0014 / 0.0007 |
| + "trending before τ" cold list (exploratory) | 0.168 | **0.071** |

- **The LLM cold towers don't help here.** The pre-fixed selection rule chooses no merge.
- **Time-local popularity finds the new movies people watch.** The streaming job already keeps it in Redis.
- **Pre-registered leakage test (H1):** a local Qwen3-4B, asked how popular a 2016 to 2018 film became, tracks the films' real reception far better when shown the title (Spearman 0.45) than when shown only genre and year (0.11). Difference +0.34, 95% CI [0.25, 0.43].
- **Effect on retrieval:** embedding titles doubles the trained cold tower's new-movie Recall@10 at w = 1. The whole gain is on movies the LLM rates as famous, so it's remembered reception, not cold-start skill.

| Cold-start new-movie Recall@10, validation, w = 1 | Title shown | Title masked (conservative) |
|---|---|---|
| Zero-shot cold tower | 0.0158 | 0.0139 |
| Trained cold tower | 0.0270 | 0.0134 |

Protocol, amendment and all numbers: [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) and [docs/DECISIONS.md](docs/DECISIONS.md) D3.1 to D3.9.

## LLM reranker: position bias and deference (Phase 4)

A local LLM (Qwen3-4B, and Qwen3.5-9B for H2) reranks the retriever's top 20 for each user, with a JSON-schema-constrained output. All results are on validation users.

- **No gain:** on 500 users, reranked NDCG@10 is 0.189 against the retriever's 0.193 (difference −0.004, 95% CI [−0.014, 0.007]), at about 9 s per user. It stays off by default.
- **Position bias:** shuffling the same 20 candidates changes the ranking a lot (Kendall tau between shuffles 0.20). The candidate shown first is ranked first 19% of the time (chance 5%).

![Reranker position-bias audit](reports/figures/reranker_audit.png)

- **Pre-registered deference test (H2):** shown wrong scores (the true values randomly reassigned), both models follow them and lose quality. True scores don't help significantly.

| Holm-adjusted, 300 users | Qwen3-4B | Qwen3.5-9B |
|---|---|---|
| Follows wrong scores (median tau with shown scores) | 0.33, p < 1e-47 | 0.44, p < 1e-47 |
| NDCG@10 change with wrong scores | −0.019, p = 0.028 | −0.027, p = 0.0002 |
| NDCG@10 change with true scores | +0.014, p = 0.064 | +0.006, p = 0.20 |

- **The bigger model defers more,** the opposite of the preregistered prediction: +0.12 in median tau, 95% CI [0.07, 0.15].

Audit: [reports/reranker_audit.md](reports/reranker_audit.md). Protocol and amendments: [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md). Results and reasoning: [docs/DECISIONS.md](docs/DECISIONS.md) D4.1 to D4.7.

## Streaming

Real MovieLens events are replayed through **Kafka**. A **Spark Structured Streaming** job keeps each user's recent positives and trending movies in **Redis**, which the API reads for every request, including users with no training history (two thirds of evaluated test users). Crash-tested: after killing and restarting the job, the stream matches the batch pipeline exactly.

| Measured (local, 24-core CPU) | |
|---|---|
| Throughput | about 92,500 events/s |
| Produce-to-Redis latency at 10,000 events/s | p50 1.9 s, p95 3.1 s |

Details: [docs/DECISIONS.md](docs/DECISIONS.md) D1.8. Every error hit while building the project, with how it was found and fixed, is in [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Serving (Phase 5)

A FastAPI service serves **ALS with fold-in**: each request computes the user's factor from their recent positives in Redis, so it works for users with no training history. One of the 10 slots goes to the most trending new or sparse movie from the streaming job, because ALS never surfaces them. Without history it returns recent popularity. The LLM reranker stays behind a flag, off by default.

| Measured | |
|---|---|
| Served Recall@10 vs offline, 17,910 test users | 0.195 vs 0.195 (identical) |
| Latency, 1 user at a time | p95 5.2 ms |
| Throughput, 8 concurrent users | 635 requests/s, p95 26.6 ms |
| With the reranker on (local Qwen3-4B) | about 7.2 s; ALS order in 19 ms if the LLM is down |

- **Model versioning:** the bundle is a registered MLflow model (`movielens-als`, alias `production`); the API gets whatever version holds the alias.
- **Docker:** the API image has no torch, pandas or MLflow, and never contains MovieLens data (license): the bundle is mounted at run time.
- **Resilience:** if Redis is down, requests still succeed with popularity and are marked degraded.
- **Found while load testing:** default numpy threading made throughput fall as concurrency rose (127 to 88 requests/s); one BLAS thread per request and 4 processes gave 6x at 8 users.
- **CI** (GitHub Actions): lint, format, tests on synthetic data, then the API image is built and smoke-tested with a synthetic model.

```bash
python -m src.serving.bundle build && python -m src.serving.bundle export --alias production
docker compose --profile serve up -d redis api
curl -s "localhost:8010/recommend/3?k=10"
```

Details: [docs/GUIDE.md](docs/GUIDE.md) Phase 5 and [docs/DECISIONS.md](docs/DECISIONS.md) D5.1 to D5.3.

## License

The code is MIT licensed ([LICENSE](LICENSE)). The MovieLens data is not part of this repository and stays under the GroupLens terms of use.
