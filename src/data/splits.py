"""Global time-based split and evaluation cohorts.

    python -m src.data.splits --propose     # print timestamp quantiles to choose t1/t2 (nothing written)
    python -m src.data.splits [--sample]    # write the split using t1/t2 from configs/data.yaml

train: ts < t1, val: t1 <= ts < t2, test: ts >= t2 (UTC). Positives: rating >= positive_threshold.
Cohorts are defined from train only:
  users (val/test): warm (>= warm_min_train_positives train positives), light (some train ratings,
    fewer positives), new (no train ratings at all)
  items: new (no train ratings), sparse (< sparse_item_max_train_ratings train ratings), established
"""

import argparse
import json
from datetime import UTC, datetime

from pyspark.sql import functions as F

from src.config import load_data_cfg
from src.data.spark import get_spark


def propose(ratings) -> None:
    n = ratings.count()
    qs = ratings.approxQuantile("timestamp", [0.70, 0.75, 0.80, 0.85, 0.90, 0.95], 0.0001)
    for q, t in zip([0.70, 0.75, 0.80, 0.85, 0.90, 0.95], qs, strict=True):
        print(f"q{q:.2f}: {datetime.fromtimestamp(t, UTC):%Y-%m-%d}")
    by_year = ratings.groupBy("year").count().orderBy("year").collect()
    print("ratings per year:", {r["year"]: r["count"] for r in by_year}, "total", n)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--propose", action="store_true")
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args(argv)
    cfg = load_data_cfg(args.config, sample=args.sample)
    spark = get_spark("splits")
    ratings = spark.read.parquet(str(cfg.parquet_dir / "ratings"))
    if args.propose:
        propose(ratings)
        return
    t1, t2 = cfg.cutoffs()
    t1s = int(datetime(t1.year, t1.month, t1.day, tzinfo=UTC).timestamp())
    t2s = int(datetime(t2.year, t2.month, t2.day, tzinfo=UTC).timestamp())

    r = ratings.withColumn(
        "split",
        F.when(F.col("timestamp") < t1s, "train").when(F.col("timestamp") < t2s, "val").otherwise("test"),
    ).withColumn("is_pos", F.col("rating") >= cfg.positive_threshold)

    train = r.where(F.col("split") == "train")
    user_train = train.groupBy("userId").agg(
        F.count("*").alias("train_ratings"), F.sum(F.col("is_pos").cast("int")).alias("train_pos")
    )
    item_train = train.groupBy("movieId").agg(F.count("*").alias("train_ratings"))

    r = (
        r.join(user_train.select("userId", "train_ratings", "train_pos"), "userId", "left")
        .withColumn(
            "user_cohort",
            F.when(F.col("train_pos") >= cfg.warm_min_train_positives, "warm")
            .when(F.col("train_ratings").isNotNull(), "light")
            .otherwise("new"),
        )
        .drop("train_ratings", "train_pos")
        .join(item_train.withColumnRenamed("train_ratings", "item_train_ratings"), "movieId", "left")
        .withColumn(
            "item_cohort",
            F.when(F.col("item_train_ratings").isNull(), "new")
            .when(F.col("item_train_ratings") < cfg.sparse_item_max_train_ratings, "sparse")
            .otherwise("established"),
        )
        .drop("item_train_ratings")
    )
    out = cfg.processed_dir / "ratings_split"
    r.repartition("split").write.mode("overwrite").partitionBy("split").parquet(str(out))
    counts = {row["split"]: row["count"] for row in spark.read.parquet(str(out)).groupBy("split").count().collect()}
    print(json.dumps({"t1": str(t1), "t2": str(t2), "rows": counts}, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
