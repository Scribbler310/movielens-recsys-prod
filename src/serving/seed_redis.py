"""Fill Redis the way the streaming job would, from the batch data, so the API can be tried without a full Kafka
replay (GUIDE 5.3). Uses the same key layout (src/streaming/keys.py):

  u:{userId}:pos   each test-split evaluation user's history (newest first), scores ts * 1e6 + movieId
  trend:{end}      positives per movie in the 24 h before t2 (the streaming job's window length)

    docker compose --profile serve up -d redis
    python -m src.serving.seed_redis [--users 2000]
"""

import argparse
import os
from datetime import UTC, datetime

import pandas as pd
import redis

from src.config import load_data_cfg
from src.streaming.keys import history_key, history_score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=0, help="0 = all evaluation users")
    ap.add_argument("--hours", type=int, default=24)
    a = ap.parse_args()
    cfg = load_data_cfg()
    r = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0"))
    d = cfg.processed_dir / "model" / "test"
    items = pd.read_parquet(d / "items.parquet", columns=["idx", "movieId"]).sort_values("idx").movieId.values
    ev = pd.read_parquet(d / "eval.parquet", columns=["userId", "tau", "history"])
    if a.users:
        ev = ev.head(a.users)
    pipe = r.pipeline(transaction=False)
    for u, tau, h in zip(ev.userId.values, ev.tau.values, ev.history.values, strict=True):
        if len(h) == 0:
            continue
        # newest first; the batch history has no per-event time here, so space events one second apart before tau
        pipe.zadd(
            history_key(int(u)), {int(items[i]): history_score(int(tau) - j, int(items[i])) for j, i in enumerate(h)}
        )
    pipe.execute()

    end = int(datetime.combine(cfg.t2, datetime.min.time(), tzinfo=UTC).timestamp())
    rt = pd.read_parquet(cfg.parquet_dir / "ratings", columns=["movieId", "rating", "timestamp"])
    win = rt[(rt.timestamp >= end - a.hours * 3600) & (rt.timestamp < end) & (rt.rating >= cfg.positive_threshold)]
    counts = win.movieId.value_counts()
    r.delete(f"trend:{end}")
    r.zadd(f"trend:{end}", {int(m): int(n) for m, n in counts.items()})
    r.zadd("trend:windows", {str(end): end})
    print(f"seeded {len(ev)} user histories and a {a.hours} h trending window ending {cfg.t2} ({len(counts)} movies)")


if __name__ == "__main__":
    main()
