"""Replay MovieLens rating events into Kafka, in event-time order, keyed by userId.

    python -m src.streaming.producer --create-topic
    python -m src.streaming.producer --splits val test --speedup 86400     # one event-day per wall second
    python -m src.streaming.producer --splits val test --max-rate          # as fast as possible (throughput)
    python -m src.streaming.producer --synthetic 5000000 --rate 50000      # virtual events for load tests

Why keyed by userId: Kafka keeps order within a partition, and a key always maps to the same partition,
so each user's events arrive in order. The streaming job relies on that for per-user history.

Message value (JSON): {"userId", "movieId", "rating", "ts" (event time, epoch s), "src" ("ml25m"|"synthetic")}.
The Kafka record timestamp is the produce time (wall clock), used to measure end-to-end latency.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

from src.config import load_data_cfg

TOPIC = "ratings"


def create_topic(bootstrap: str, partitions: int, recreate: bool = False) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap})
    if TOPIC in admin.list_topics(timeout=10).topics:
        if not recreate:
            print(f"topic {TOPIC} exists")
            return
        admin.delete_topics([TOPIC])[TOPIC].result()
        while TOPIC in admin.list_topics(timeout=10).topics:
            time.sleep(0.5)
        time.sleep(2)
        print(f"deleted topic {TOPIC}")
    fut = admin.create_topics([NewTopic(TOPIC, num_partitions=partitions, replication_factor=1)])[TOPIC]
    fut.result()
    print(f"created topic {TOPIC} with {partitions} partitions")


def load_events(cfg, splits: list[str], limit: int | None) -> pd.DataFrame:
    root = cfg.processed_dir / "ratings_split"
    parts = [
        pd.read_parquet(root / f"split={s}", columns=["userId", "movieId", "rating", "timestamp"]) for s in splits
    ]
    df = pd.concat(parts).sort_values(["timestamp", "userId", "movieId"], kind="stable").reset_index(drop=True)
    return df.head(limit) if limit else df


def synthetic_events(cfg, n: int, seed: int) -> pd.DataFrame:
    """Virtual events with MovieLens-like marginals: items drawn by train popularity, ratings by the
    train rating distribution, users from a fresh id range with a heavy-tailed activity level."""
    rng = np.random.default_rng(seed)
    t1 = cfg.t1
    items = pd.read_parquet(cfg.processed_dir / "features" / f"cutoff={t1}" / "items", columns=["movieId", "n_ratings"])
    items = items[items.n_ratings > 0]
    p_item = (items.n_ratings / items.n_ratings.sum()).to_numpy()
    dist = pd.read_parquet(cfg.processed_dir / "ratings_split" / "split=train", columns=["rating"]).rating
    dist = dist.value_counts(normalize=True).sort_index()
    rating_vals, p_rating = dist.index.to_numpy(), dist.to_numpy()
    users = 100_000_000 + rng.zipf(1.3, n) % 2_000_000
    start = int(pd.Timestamp("2019-11-22", tz="UTC").timestamp())
    return pd.DataFrame(
        {
            "userId": users.astype("int64"),
            "movieId": rng.choice(items.movieId.to_numpy(), n, p=p_item),
            "rating": rng.choice(rating_vals, n, p=p_rating),
            "timestamp": start + np.arange(n) // 100,  # 100 events per virtual second
        }
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="127.0.0.1:9092")
    ap.add_argument("--create-topic", action="store_true")
    ap.add_argument("--recreate-topic", action="store_true", help="delete and recreate the topic (fresh replay)")
    ap.add_argument("--partitions", type=int, default=12)
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sample", action="store_true")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--speedup", type=float, help="event-time seconds replayed per wall-clock second")
    g.add_argument("--rate", type=float, help="fixed events per second")
    g.add_argument("--max-rate", action="store_true")
    ap.add_argument("--synthetic", type=int, help="send N virtual events instead of MovieLens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", default="data/stream/producer_report.json")
    args = ap.parse_args(argv)

    if args.create_topic or args.recreate_topic:
        create_topic(args.bootstrap, args.partitions, recreate=args.recreate_topic)
        return
    cfg = load_data_cfg(sample=args.sample)
    if args.synthetic:
        df = synthetic_events(cfg, args.synthetic, args.seed)
    else:
        df = load_events(cfg, args.splits, args.limit)
    src = "synthetic" if args.synthetic else "ml25m"
    n = len(df)
    print(f"producing {n:,} {src} events to {TOPIC}")

    errors = 0

    def on_delivery(err, _msg):
        nonlocal errors
        if err is not None:
            errors += 1

    p = Producer(
        {
            "bootstrap.servers": args.bootstrap,
            "enable.idempotence": True,  # no duplicates from producer retries
            "acks": "all",
            "compression.type": "zstd",
            "linger.ms": 20,
            "batch.size": 1_000_000,
            "queue.buffering.max.messages": 1_000_000,
        }
    )
    u, m, r, t = (df[c].to_numpy() for c in ["userId", "movieId", "rating", "timestamp"])
    t0_wall = time.perf_counter()
    t0_event = int(t[0])
    for i in range(n):
        if args.speedup:
            due = (int(t[i]) - t0_event) / args.speedup
            lag = due - (time.perf_counter() - t0_wall)
            if lag > 0:
                time.sleep(lag)
        elif args.rate:
            lag = i / args.rate - (time.perf_counter() - t0_wall)
            if lag > 0:
                time.sleep(lag)
        value = json.dumps(
            {"userId": int(u[i]), "movieId": int(m[i]), "rating": float(r[i]), "ts": int(t[i]), "src": src}
        )
        while True:
            try:
                p.produce(TOPIC, key=str(int(u[i])), value=value, on_delivery=on_delivery)
                break
            except BufferError:
                p.poll(0.05)
        if i % 10_000 == 0:
            p.poll(0)
        if i and i % 500_000 == 0:
            el = time.perf_counter() - t0_wall
            print(f"  {i:,} sent, {i / el:,.0f} events/s")
    p.flush()
    wall = time.perf_counter() - t0_wall
    rep = {
        "source": src,
        "events": n,
        "delivery_errors": errors,
        "wall_seconds": round(wall, 2),
        "events_per_second": round(n / wall),
        "mode": "speedup" if args.speedup else "rate" if args.rate else "max",
        "speedup": args.speedup,
        "rate": args.rate,
        "event_time_span_days": round((int(t[-1]) - t0_event) / 86400, 1),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
