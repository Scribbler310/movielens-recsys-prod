"""User and item features from ratings strictly before a cutoff.

    python -m src.data.features_spark --cutoff t1 [--sample]   # features for validation (train window)
    python -m src.data.features_spark --cutoff t2 [--sample]   # features for the final test run (train + val)

Everything here uses only rows with ts < cutoff, including tags (tags.csv has timestamps).
The tag genome has no timestamps: it is written once as a static item attribute and flagged in
the README (it was computed in Nov 2019, after both cutoffs; docs/DECISIONS.md D1.4).

Outputs, under processed/features/cutoff=<date>/:
  users      userId, n_ratings, n_pos, mean_rating, last_ts, recency_days, history (last N positive
             movieIds, newest first), history_max_ts
  items      every movie in the catalog: movieId, release_year, genre_list, has_genome, n_ratings, n_pos,
             mean_rating, pop_q (share of all positives, the sampling probability used by logQ),
             first_ts, top_tags, top_tags_max_ts
And processed/genome: movieId, genome (1,128 relevance scores ordered by tagId).
"""

import argparse
import json
from datetime import UTC, datetime

from pyspark.sql import Window
from pyspark.sql import functions as F

from src.config import load_data_cfg
from src.data.spark import get_spark


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", choices=["t1", "t2"], required=True)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args(argv)
    cfg = load_data_cfg(args.config, sample=args.sample)
    t1, t2 = cfg.cutoffs()
    cutoff = t1 if args.cutoff == "t1" else t2
    cut_s = int(datetime(cutoff.year, cutoff.month, cutoff.day, tzinfo=UTC).timestamp())
    spark = get_spark(f"features-{args.cutoff}")
    pq = cfg.parquet_dir
    out = cfg.processed_dir / "features" / f"cutoff={cutoff}"

    ratings = (
        spark.read.parquet(str(pq / "ratings"))
        .where(F.col("timestamp") < cut_s)
        .withColumn("is_pos", F.col("rating") >= cfg.positive_threshold)
    )

    # users
    pos = ratings.where("is_pos")
    w = Window.partitionBy("userId").orderBy(F.col("timestamp").desc(), F.col("movieId").desc())
    hist = (
        pos.withColumn("rn", F.row_number().over(w))
        .where(F.col("rn") <= cfg.history_len)
        .groupBy("userId")
        .agg(
            F.sort_array(F.collect_list(F.struct("rn", "movieId"))).alias("h"),
            F.max("timestamp").alias("history_max_ts"),
        )
        .select("userId", F.col("h.movieId").alias("history"), "history_max_ts")
    )
    users = (
        ratings.groupBy("userId")
        .agg(
            F.count("*").alias("n_ratings"),
            F.sum(F.col("is_pos").cast("int")).alias("n_pos"),
            F.avg("rating").alias("mean_rating"),
            F.max("timestamp").alias("last_ts"),
        )
        .withColumn("recency_days", (F.lit(cut_s) - F.col("last_ts")) / 86400.0)
        .join(hist, "userId", "left")
    )
    users.write.mode("overwrite").parquet(str(out / "users"))

    # items: aggregates on the window, then joined onto the full catalog so cold items keep a row
    total_pos = pos.count()
    agg = ratings.groupBy("movieId").agg(
        F.count("*").alias("n_ratings"),
        F.sum(F.col("is_pos").cast("int")).alias("n_pos"),
        F.avg("rating").alias("mean_rating"),
        F.min("timestamp").alias("first_ts"),
    )
    tags = spark.read.parquet(str(pq / "tags")).where(F.col("timestamp") < cut_s)
    tag_counts = tags.groupBy("movieId", "tag_norm").agg(
        F.countDistinct("userId").alias("n_users"), F.max("timestamp").alias("max_ts")
    )
    wt = Window.partitionBy("movieId").orderBy(F.col("n_users").desc(), F.col("tag_norm"))
    top_tags = (
        tag_counts.withColumn("rn", F.row_number().over(wt))
        .where(F.col("rn") <= cfg.top_tags_k)
        .groupBy("movieId")
        .agg(
            F.sort_array(F.collect_list(F.struct("rn", "tag_norm"))).alias("t"),
            F.max("max_ts").alias("top_tags_max_ts"),
        )
        .select("movieId", F.col("t.tag_norm").alias("top_tags"), "top_tags_max_ts")
    )
    genome_ids = spark.read.parquet(str(pq / "genome_scores")).select("movieId").distinct()
    movies = spark.read.parquet(str(pq / "movies")).select("movieId", "release_year", "genre_list")
    items = (
        movies.join(genome_ids.withColumn("has_genome", F.lit(True)), "movieId", "left")
        .join(agg, "movieId", "left")
        .join(top_tags, "movieId", "left")
        .fillna({"has_genome": False, "n_ratings": 0, "n_pos": 0})
        .withColumn("pop_q", F.col("n_pos") / F.lit(total_pos))
    )
    items.write.mode("overwrite").parquet(str(out / "items"))

    # genome: static, written once per output dir
    g = spark.read.parquet(str(pq / "genome_scores"))
    genome = (
        g.groupBy("movieId")
        .agg(F.sort_array(F.collect_list(F.struct("tagId", "relevance"))).alias("s"))
        .select("movieId", F.col("s.relevance").cast("array<float>").alias("genome"))
    )
    genome.write.mode("overwrite").parquet(str(cfg.processed_dir / "genome"))

    u = spark.read.parquet(str(out / "users"))
    it = spark.read.parquet(str(out / "items"))
    print(
        json.dumps(
            {
                "cutoff": str(cutoff),
                "users": u.count(),
                "users_with_history": u.where(F.col("history").isNotNull()).count(),
                "items_catalog": it.count(),
                "items_with_ratings": it.where("n_ratings > 0").count(),
                "items_with_tags": it.where(F.col("top_tags").isNotNull()).count(),
                "items_with_genome": it.where("has_genome").count(),
                "positives": total_pos,
            },
            indent=2,
        )
    )
    spark.stop()


if __name__ == "__main__":
    main()
