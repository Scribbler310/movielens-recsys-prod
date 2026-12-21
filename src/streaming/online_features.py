"""Spark Structured Streaming: Kafka `ratings` -> online features in Redis, plus a raw Parquet sink.

    docker compose --profile stream run --rm spark python -m src.streaming.online_features [--idle-stop 60]

Three queries share one Kafka source:
  raw      every event appended to data/stream/events (Parquet, partitioned by event date), so the stream
           can be checked against the batch pipeline (src/streaming/parity.py)
  history  per user, the last N positive movies in a Redis sorted set `u:{userId}:pos` (member movieId,
           score ts * 1e6 + movieId, see keys.history_score), plus `u:{userId}:last` (latest event time).
           This is what the history-based user tower reads for users who have no training history.
  trending positives per movie in sliding event-time windows (24 h long, every 6 h), in sorted sets
           `trend:{window_end}`; `trend:windows` lists window ends. Old windows are deleted.

Every Redis write is idempotent (ZADD with fixed scores, overwrite of full window counts, max for
`last`), so a micro-batch replayed after a crash cannot double-count. Spark's checkpoints track Kafka
offsets. Per-batch latency (Redis write time minus Kafka produce time) goes to data/stream/metrics.
"""

import argparse
import json
import os
import time
from pathlib import Path

import redis
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.config import load_data_cfg
from src.data.spark import get_spark
from src.streaming.keys import history_key, history_score, last_key

SCHEMA = T.StructType(
    [
        T.StructField("userId", T.LongType()),
        T.StructField("movieId", T.IntegerType()),
        T.StructField("rating", T.DoubleType()),
        T.StructField("ts", T.LongType()),
        T.StructField("src", T.StringType()),
    ]
)
OUT = Path("data/stream")
# keep u:last as the max event time seen, whatever order batches arrive in
MAX_SCRIPT = (
    "local c = redis.call('GET', KEYS[1]); if (not c) or tonumber(ARGV[1]) > tonumber(c) then "
    "redis.call('SET', KEYS[1], ARGV[1]) end; return 1"
)


def redis_client() -> redis.Redis:
    return redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))


def logged(name: str, fn):
    """Write any Python error from a micro-batch function to data/stream/metrics/errors.log before
    re-raising, so the real cause is visible even if Spark's error reporting fails on a long message."""

    def run(batch: DataFrame, batch_id: int) -> None:
        try:
            fn(batch, batch_id)
        except Exception:
            import traceback

            (OUT / "metrics").mkdir(parents=True, exist_ok=True)
            with open(OUT / "metrics" / "errors.log", "a") as f:
                f.write(f"--- {name} batch {batch_id}\n{traceback.format_exc()[-4000:]}\n")
            raise

    return run


def write_history(history_len: int, threshold: float):
    def run(batch: DataFrame, batch_id: int) -> None:
        t_start = time.time()
        stats = batch.agg(
            F.count("*").alias("n"),
            F.percentile_approx(F.col("kafka_ts").cast("double"), [0.05, 0.5]).alias("q"),
            F.min("ts").alias("ev_min"),
            F.max("ts").alias("ev_max"),
        ).first()
        if not stats["n"]:
            return

        def part(rows):
            r = redis_client()
            mx = r.register_script(MAX_SCRIPT)
            pipe = r.pipeline(transaction=False)
            touched = set()
            for i, row in enumerate(rows):
                u = row["userId"]
                if row["rating"] >= threshold:
                    pipe.zadd(history_key(u), {row["movieId"]: history_score(row["ts"], row["movieId"])})
                    touched.add(u)
                mx(keys=[last_key(u)], args=[row["ts"]], client=pipe)
                if i % 5000 == 4999:
                    pipe.execute()
            for u in touched:  # keep the newest N positives
                pipe.zremrangebyrank(history_key(u), 0, -(history_len + 1))
            pipe.execute()

        batch.select("userId", "movieId", "rating", "ts").foreachPartition(part)
        now = time.time()
        q05, q50 = stats["q"]
        rec = {
            "batch": batch_id,
            "rows": stats["n"],
            "write_seconds": round(now - t_start, 3),
            "latency_p50_s": round(now - q50, 3),
            "latency_p95_s": round(now - q05, 3),  # oldest 5% of produce times = slowest events
            "event_time_min": stats["ev_min"],
            "event_time_max": stats["ev_max"],
            "wall": round(now, 3),
        }
        (OUT / "metrics").mkdir(parents=True, exist_ok=True)
        with open(OUT / "metrics" / "history_batches.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    return run


def write_trending(keep_windows: int):
    def run(batch: DataFrame, batch_id: int) -> None:
        rows = batch.select(F.col("window.end").cast("long").alias("end"), "movieId", "n").collect()
        if not rows:
            return
        r = redis_client()
        pipe = r.pipeline(transaction=False)
        ends = set()
        for row in rows:  # update mode emits each changed window's full count: overwrite is idempotent
            pipe.zadd(f"trend:{row['end']}", {row["movieId"]: row["n"]})
            ends.add(row["end"])
        for e in ends:
            pipe.zadd("trend:windows", {str(e): e})
        pipe.execute()
        all_ends = [int(x) for x in r.zrange("trend:windows", 0, -1)]
        for e in all_ends[:-keep_windows]:
            r.delete(f"trend:{e}")
            r.zrem("trend:windows", str(e))

    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP", "kafka:19092"))
    ap.add_argument("--max-offsets", type=int, default=200_000, help="max Kafka records per micro-batch")
    ap.add_argument("--trigger", default="2 seconds")
    ap.add_argument("--idle-stop", type=int, default=0, help="stop after this many seconds with no new data")
    ap.add_argument("--keep-windows", type=int, default=28, help="trending windows kept (28 x 6 h = 7 days)")
    ap.add_argument("--reset", action="store_true", help="delete checkpoints and outputs first")
    ap.add_argument("--queries", nargs="+", default=["raw", "history", "trending"])
    ap.add_argument("--chk", default=str(OUT / "_chk"), help="checkpoint root")
    args = ap.parse_args(argv)
    cfg = load_data_cfg()

    if args.reset:
        import shutil

        shutil.rmtree(args.chk, ignore_errors=True)
        shutil.rmtree(OUT / "events", ignore_errors=True)
        shutil.rmtree(OUT / "metrics", ignore_errors=True)
        redis_client().flushdb()

    spark = get_spark("online-features")
    spark.conf.set(
        "spark.sql.streaming.stateStore.providerClass",
        "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider",
    )
    src = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", "ratings")
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", args.max_offsets)
        .load()
    )
    ev = (
        src.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("e"), F.col("timestamp").alias("kafka_ts"))
        .select("e.*", "kafka_ts")
        .withColumn("event_ts", F.timestamp_seconds("ts"))
        .withColumn("event_date", F.to_date("event_ts"))
    )

    chk = Path(args.chk)
    builders = {
        "raw": lambda: (
            ev.drop("kafka_ts")
            .writeStream.format("parquet")
            .option("path", str(OUT / "events"))
            .option("checkpointLocation", str(chk / "raw"))
            .partitionBy("event_date")
            .trigger(processingTime=args.trigger)
            .start()
        ),
        "history": lambda: (
            ev.writeStream.foreachBatch(logged("history", write_history(cfg.history_len, cfg.positive_threshold)))
            .option("checkpointLocation", str(chk / "history"))
            .trigger(processingTime=args.trigger)
            .start()
        ),
        "trending": lambda: (
            ev.where(F.col("rating") >= cfg.positive_threshold)
            .withWatermark("event_ts", "2 hours")
            .groupBy(F.window("event_ts", "24 hours", "6 hours"), "movieId")
            .agg(F.count("*").alias("n"))
            .writeStream.outputMode("update")
            .foreachBatch(logged("trending", write_trending(args.keep_windows)))
            .option("checkpointLocation", str(chk / "trending"))
            .trigger(processingTime=args.trigger)
            .start()
        ),
    }
    queries = {name: builders[name]() for name in args.queries}
    lead = next(iter(queries.values()))
    print("streaming queries started:", list(queries))

    if not args.idle_stop:
        spark.streams.awaitAnyTermination()
        return
    # the idle timer starts only after the first non-empty batch, so a job started before its producer
    # does not give up early (TROUBLESHOOTING T17)
    idle_since, seen = None, None
    while True:
        time.sleep(5)
        for name, q in queries.items():
            if q.exception():
                raise RuntimeError(f"{name} failed: {q.exception()}")
            # a JVM Error (e.g. StackOverflowError) kills the query thread without setting exception()
            if not q.isActive:
                raise RuntimeError(f"{name} stopped without an exception (thread died; see driver log)")
        lp = lead.lastProgress
        if lp and lp.get("batchId") != seen:
            seen = lp.get("batchId")
            if lp.get("numInputRows", 0) > 0:
                idle_since = time.time()
        if idle_since is not None and time.time() - idle_since > args.idle_stop:
            break
    for q in queries.values():
        q.stop()
    print(json.dumps({q: (queries[q].lastProgress or {}).get("batchId") for q in queries}))
    spark.stop()


if __name__ == "__main__":
    main()
