"""Dataset statistics and split audit (SplitLight-style checks). Writes <out_dir>/reports/data_stats.json;
the full run on the project's own config also writes the committed copy, reports/data_stats.json.

    python -m src.data.stats [--sample]
"""

import argparse
import json
from pathlib import Path

from pyspark.sql import functions as F

from src.config import load_data_cfg
from src.data.spark import get_spark

DEFAULT_CONFIG = "configs/data.yaml"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    cfg = load_data_cfg(args.config, sample=args.sample)
    spark = get_spark("stats")
    r = spark.read.parquet(str(cfg.processed_dir / "ratings_split"))
    genome_ids = spark.read.parquet(str(cfg.processed_dir / "genome")).select("movieId")
    r = r.join(genome_ids.withColumn("has_genome", F.lit(True)), "movieId", "left").fillna({"has_genome": False})
    n_catalog = spark.read.parquet(str(cfg.parquet_dir / "movies")).count()
    s: dict = {"t1": str(cfg.t1), "t2": str(cfg.t2), "positive_threshold": cfg.positive_threshold}

    per = (
        r.groupBy("split")
        .agg(
            F.count("*").alias("ratings"),
            F.sum(F.col("is_pos").cast("int")).alias("positives"),
            F.countDistinct("userId").alias("users"),
            F.countDistinct("movieId").alias("items"),
            F.min("ts").alias("first"),
            F.max("ts").alias("last"),
        )
        .collect()
    )
    s["splits"] = {
        x["split"]: {
            "ratings": x["ratings"],
            "positives": x["positives"],
            "users": x["users"],
            "items": x["items"],
            "first": str(x["first"].date()),
            "last": str(x["last"].date()),
            "days": (x["last"] - x["first"]).days,
        }
        for x in per
    }
    total = sum(v["ratings"] for v in s["splits"].values())
    for v in s["splits"].values():
        v["share"] = round(v["ratings"] / total, 4)

    ev = r.where(F.col("split") != "train")

    def shares(col: str) -> dict:
        out = {}
        for sp in ["val", "test"]:
            d = ev.where(F.col("split") == sp)
            rows = (
                d.groupBy(col)
                .agg(
                    F.countDistinct("userId").alias("users"),
                    F.sum(F.col("is_pos").cast("int")).alias("positives"),
                    F.countDistinct("movieId").alias("items"),
                )
                .collect()
            )
            tot = sum(x["positives"] for x in rows)
            out[sp] = {
                x[col]: {
                    "users": x["users"],
                    "items": x["items"],
                    "positives": x["positives"],
                    "positive_share": round(x["positives"] / tot, 4),
                }
                for x in rows
            }
        return out

    s["user_cohorts"] = shares("user_cohort")
    s["item_cohorts"] = shares("item_cohort")

    # H1 eligibility: new items with >= 5 positives in the evaluation window
    s["h1_eligible_new_items"] = {
        sp: ev.where((F.col("split") == sp) & (F.col("item_cohort") == "new") & F.col("is_pos"))
        .groupBy("movieId")
        .count()
        .where("count >= 5")
        .count()
        for sp in ["val", "test"]
    }
    s["genome"] = {
        "catalog_items_with_genome": genome_ids.count(),
        "catalog_items": n_catalog,
        "positive_share_with_genome": {
            sp: round(
                ev.where((F.col("split") == sp) & F.col("is_pos") & F.col("has_genome")).count()
                / ev.where((F.col("split") == sp) & F.col("is_pos")).count(),
                4,
            )
            for sp in ["val", "test"]
        },
    }
    # SplitLight-style checks
    s["checks"] = {
        "rows_total": total,
        "duplicate_user_item_ts": r.groupBy("userId", "movieId", "timestamp").count().where("count > 1").count(),
        "duplicate_user_item": r.groupBy("userId", "movieId").count().where("count > 1").count(),
    }
    out = cfg.out_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_stats.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    # Any other config (the tests' synthetic data) must not overwrite the committed report (TROUBLESHOOTING T41).
    if not cfg.is_sample and args.config == DEFAULT_CONFIG:
        Path("reports").mkdir(exist_ok=True)
        Path("reports/data_stats.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))
    spark.stop()
    return s


if __name__ == "__main__":
    main()
