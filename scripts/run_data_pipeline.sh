#!/usr/bin/env bash
# Phase 1 data pipeline, run in the Spark container: ingest -> splits -> features (t1, t2) -> stats.
#   bash scripts/run_data_pipeline.sh            # full MovieLens 25M (about 3 minutes)
#   bash scripts/run_data_pipeline.sh --sample   # about 4% of users, same code path
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f data/raw/ml-25m/ratings.csv ] || .venv/Scripts/python scripts/download_data.py
run() { docker compose run --rm spark python -m "$@" 2>&1 | grep -vE "WARN|log4j|setLogLevel|Container .*(Creat|Start)"; }
run src.data.ingest_spark "$@"
run src.data.splits "$@"
run src.data.features_spark --cutoff t1 "$@"
run src.data.features_spark --cutoff t2 "$@"
run src.data.stats "$@" > /dev/null
echo "stats written under data/$([ "${1:-}" = "--sample" ] && echo sample || echo full)/reports/"
