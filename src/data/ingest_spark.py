"""MovieLens 25M CSVs -> Parquet (ratings partitioned by year).

Run inside the Spark container:
    docker compose run --rm spark python -m src.data.ingest_spark [--sample]

--sample keeps a deterministic subset of users (hash of userId), with all of their ratings and tags,
so histories stay intact. Movies, links and the genome are kept whole (they are small and static).
"""

import argparse
import json

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.config import DataCfg, load_data_cfg
from src.data.spark import get_spark
from src.data.text_fix import repair_mojibake

SCHEMAS = {
    "ratings": "userId INT, movieId INT, rating DOUBLE, timestamp LONG",
    "tags": "userId INT, movieId INT, tag STRING, timestamp LONG",
    "movies": "movieId INT, title STRING, genres STRING",
    "links": "movieId INT, imdbId STRING, tmdbId STRING",
    "genome-scores": "movieId INT, tagId INT, relevance DOUBLE",
    "genome-tags": "tagId INT, tag STRING",
}


def read_csv(spark, cfg: DataCfg, name: str) -> DataFrame:
    return (
        spark.read.option("header", True)
        .option("quote", '"')
        .option("escape", '"')
        .option("multiLine", False)
        .option("encoding", "UTF-8")
        .schema(SCHEMAS[name])
        .csv(str(cfg.raw_dir / f"{name}.csv"))
    )


def user_filter(df: DataFrame, cfg: DataCfg) -> DataFrame:
    if not cfg.is_sample:
        return df
    return df.where(F.pmod(F.xxhash64("userId"), F.lit(100)) < cfg.sample.user_percent)


def write_tags(spark, cfg: DataCfg) -> int:
    """Tags with upstream mojibake repaired BEFORE lowercasing (lowercasing breaks the round trip, T30)."""
    fix = F.udf(repair_mojibake, T.StringType())
    tags = user_filter(read_csv(spark, cfg, "tags"), cfg)
    tags = (
        tags.where(F.col("tag").isNotNull())
        .withColumn("tag", fix(F.col("tag")))
        .withColumn("tag_norm", F.lower(F.trim(F.col("tag"))))
        .withColumn("ts", F.timestamp_seconds("timestamp"))
    )
    tags.write.mode("overwrite").parquet(str(cfg.parquet_dir / "tags"))
    return spark.read.parquet(str(cfg.parquet_dir / "tags")).count()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--only", choices=["tags"], help="rewrite just this table (T30 tag repair)")
    args = ap.parse_args(argv)
    cfg = load_data_cfg(args.config, sample=args.sample)
    spark = get_spark("ingest")
    out = cfg.parquet_dir
    counts = {}

    if args.only == "tags":
        print(json.dumps({"tags": write_tags(spark, cfg)}))
        spark.stop()
        return

    ratings = user_filter(read_csv(spark, cfg, "ratings"), cfg)
    ratings = ratings.withColumn("ts", F.timestamp_seconds("timestamp")).withColumn("year", F.year("ts"))
    ratings.repartition("year").write.mode("overwrite").partitionBy("year").parquet(str(out / "ratings"))
    counts["ratings"] = spark.read.parquet(str(out / "ratings")).count()

    counts["tags"] = write_tags(spark, cfg)

    movies = read_csv(spark, cfg, "movies")
    year_re = r"\((\d{4})\)\s*$"
    movies = (
        movies.withColumn("year_str", F.regexp_extract("title", year_re, 1))
        .withColumn("release_year", F.when(F.col("year_str") != "", F.col("year_str").cast(T.IntegerType())))
        .withColumn("title_clean", F.trim(F.regexp_replace("title", year_re, "")))
        .withColumn(
            "genre_list",
            F.when(F.col("genres") == "(no genres listed)", F.array().cast("array<string>")).otherwise(
                F.split("genres", r"\|")
            ),
        )
        .drop("year_str")
    )
    movies.write.mode("overwrite").parquet(str(out / "movies"))
    counts["movies"] = movies.count()

    for name in ["links", "genome-scores", "genome-tags"]:
        df = read_csv(spark, cfg, name)
        df.write.mode("overwrite").parquet(str(out / name.replace("-", "_")))
        counts[name] = df.count()

    print(json.dumps({"out": str(out), "sample": cfg.is_sample, "rows": counts}, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
