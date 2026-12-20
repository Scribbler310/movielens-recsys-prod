#!/usr/bin/env bash
# Streaming benchmarks (docs/GUIDE.md 1.8). Needs: docker compose --profile stream up -d kafka redis
#   bash scripts/stream_benchmark.sh throughput        # replay val+test (4.97M) as a backlog, measure events/s
#   bash scripts/stream_benchmark.sh latency 2000 120  # 2,000 events/s for 120 s while the job runs
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
job() { docker compose --profile stream run --rm spark python -m src.streaming.online_features "$@" 2>&1 \
        | grep -E '^\{|RuntimeError|StackOverflow' || true; }
case "${1:-}" in
  throughput)
    $PY -m src.streaming.producer --recreate-topic
    $PY -m src.streaming.producer --splits val test --max-rate | grep -E 'events_per_second|delivery_errors'
    job --reset --idle-stop 20
    $PY -m src.streaming.bench_report --name throughput
    $PY -m src.streaming.parity --splits val test | grep -E '"ok"|mismatch|identical' ;;
  latency)
    rate=${2:-2000}; secs=${3:-120}
    $PY -m src.streaming.producer --recreate-topic
    docker rm -f stream-latency >/dev/null 2>&1 || true
    docker compose --profile stream run -d --name stream-latency spark \
      python -m src.streaming.online_features --reset --idle-stop 15 >/dev/null 2>&1
    sleep 25   # let Spark start and subscribe before events flow
    $PY -m src.streaming.producer --splits test --rate "$rate" --limit $((rate * secs)) \
      --report "data/stream/producer_latency_${rate}.json" | grep -E 'events_per_second|delivery_errors'
    docker wait stream-latency >/dev/null; docker rm stream-latency >/dev/null
    $PY -m src.streaming.bench_report --name "latency_${rate}" --skip 2 ;;
  *) echo "usage: $0 throughput | latency [rate] [seconds]"; exit 1 ;;
esac
