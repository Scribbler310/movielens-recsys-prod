# movielens-recsys-prod

A production-style movie recommender on MovieLens 25M: time-based splits with leakage tests, Spark ALS and a two-tower model with corrected logQ, LLM cold-start retrieval, an audited LLM reranker, and MLflow, FastAPI and Docker. It runs locally on an AMD GPU, with no paid services.

Status: Phase 0 (environment) done. See [docs/GUIDE.md](docs/GUIDE.md) for every step and [docs/DECISIONS.md](docs/DECISIONS.md) for why.

## Setup (Windows, AMD GPU)

```bash
bash scripts/setup-venv.sh          # .venv with GPU PyTorch (AMD ROCm wheel) and all pinned dependencies
docker compose build spark          # Spark 4.3 container for the data pipeline
```
