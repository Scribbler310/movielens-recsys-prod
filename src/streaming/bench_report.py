"""Summarize a streaming run from data/stream/metrics/history_batches.jsonl.

    python -m src.streaming.bench_report --name throughput
    python -m src.streaming.bench_report --name latency_2000 --skip 3

Throughput: events / wall time from the first batch's start to the last batch's end.
Latency: per batch, Redis-write time minus the batch's median (p50) and 5th-percentile (p95) Kafka produce
time; reported as row-weighted percentiles over batches, after skipping warm-up batches. Includes the
trigger interval (2 s): an event waits on average half a trigger before its batch starts.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--skip", type=int, default=0, help="warm-up batches to ignore")
    args = ap.parse_args()
    L = [json.loads(x) for x in open("data/stream/metrics/history_batches.jsonl")]
    L = [x for x in L if x["rows"] > 0][args.skip :]
    rows = np.array([x["rows"] for x in L])
    start = L[0]["wall"] - L[0]["write_seconds"]
    wall = L[-1]["wall"] - start
    p50 = np.array([x["latency_p50_s"] for x in L])
    p95 = np.array([x["latency_p95_s"] for x in L])

    def wq(v, q):
        o = np.argsort(v)
        c = np.cumsum(rows[o]) / rows.sum()
        return float(v[o][np.searchsorted(c, q)])

    rep = {
        "name": args.name,
        "batches": len(L),
        "events": int(rows.sum()),
        "wall_seconds": round(wall, 1),
        "events_per_second": round(rows.sum() / wall),
        "latency_p50_s": round(wq(p50, 0.5), 2),
        "latency_p95_s": round(wq(p95, 0.95), 2),
        "latency_max_s": round(float(p95.max()), 2),
    }
    out = Path("reports/streaming")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
