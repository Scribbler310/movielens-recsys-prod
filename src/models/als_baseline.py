"""Spark MLlib ALS (implicit feedback on positives), trained in the Spark container.

    docker compose run --rm spark python -m src.models.als_baseline --split val --rank 64 --alpha 20 --reg 0.05

Trains on positives before the cutoff (rating >= threshold, binary preference). Writes user and item factors
to processed/model/<split>/als/<tag>/ for scoring on the GPU (src/models/als_eval.py).
"""

import argparse
import json
import time
from datetime import UTC, datetime

from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

from src.config import load_data_cfg
from src.data.spark import get_spark


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--reg", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_data_cfg()
    t1, t2 = cfg.cutoffs()
    cut = t1 if args.split == "val" else t2
    cut_s = int(datetime(cut.year, cut.month, cut.day, tzinfo=UTC).timestamp())
    spark = get_spark("als")
    spark.sparkContext.setCheckpointDir("/tmp/als-chk")
    d = cfg.processed_dir / "model" / args.split
    items = spark.read.parquet(str(d / "items.parquet")).select("movieId", "idx")
    pos = (
        spark.read.parquet(str(cfg.parquet_dir / "ratings"))
        .where((F.col("timestamp") < cut_s) & (F.col("rating") >= cfg.positive_threshold))
        .join(items, "movieId")
        .select("userId", F.col("idx").alias("item"), F.lit(1.0).alias("pref"))
    )
    als = ALS(
        rank=args.rank,
        maxIter=args.iters,
        regParam=args.reg,
        alpha=args.alpha,
        implicitPrefs=True,
        userCol="userId",
        itemCol="item",
        ratingCol="pref",
        seed=args.seed,
        coldStartStrategy="drop",
        checkpointInterval=4,
    )
    t0 = time.time()
    model = als.fit(pos)
    secs = time.time() - t0
    tag = f"r{args.rank}_a{args.alpha:g}_l{args.reg:g}"
    out = d / "als" / tag
    model.userFactors.write.mode("overwrite").parquet(str(out / "users"))
    model.itemFactors.write.mode("overwrite").parquet(str(out / "items"))
    meta = {**vars(args), "tag": tag, "train_seconds": round(secs, 1), "positives": pos.count()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
    spark.stop()


if __name__ == "__main__":
    main()
