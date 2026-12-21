"""Leakage checks for the time-based split and the train-window features.
Each test states the rule it enforces. They run on synthetic data in CI and on the real data
locally with RECSYS_REAL=1 (docs/GUIDE.md 1.6)."""

from datetime import UTC, date, datetime

import pytest

F = pytest.importorskip("pyspark.sql.functions")


def secs(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())


@pytest.fixture(scope="module")
def ratings(pipeline, spark):
    return spark.read.parquet(str(pipeline.processed_dir / "ratings_split"))


def feats(pipeline, spark, which: str, table: str):
    cut = pipeline.t1 if which == "t1" else pipeline.t2
    return spark.read.parquet(str(pipeline.processed_dir / "features" / f"cutoff={cut}" / table)), secs(cut)


def test_split_boundaries_are_strict(pipeline, ratings):
    """train < t1 <= val < t2 <= test, by timestamp."""
    t1, t2 = secs(pipeline.t1), secs(pipeline.t2)
    b = {
        r["split"]: (r["lo"], r["hi"])
        for r in ratings.groupBy("split").agg(F.min("timestamp").alias("lo"), F.max("timestamp").alias("hi")).collect()
    }
    assert b["train"][1] < t1 <= b["val"][0]
    assert b["val"][1] < t2 <= b["test"][0]


def test_every_rating_in_exactly_one_split(pipeline, ratings, spark):
    """No row lost or duplicated, and no (user, item, timestamp) tuple shared across splits."""
    raw = spark.read.parquet(str(pipeline.parquet_dir / "ratings")).count()
    assert ratings.count() == raw
    assert ratings.select("userId", "movieId", "timestamp").distinct().count() == raw


@pytest.mark.parametrize("which", ["t1", "t2"])
def test_tags_in_features_predate_cutoff(pipeline, spark, which):
    """tags.csv has timestamps: no tag written at or after the cutoff may reach item features."""
    items, cut = feats(pipeline, spark, which, "items")
    assert items.where(F.col("top_tags_max_ts") >= cut).count() == 0


def test_synthetic_late_tags_are_actually_dropped(pipeline, spark):
    """Guard against the test above passing vacuously: tags after t1 exist in the raw data."""
    tags = spark.read.parquet(str(pipeline.parquet_dir / "tags"))
    assert tags.where(F.col("timestamp") >= secs(pipeline.t1)).count() > 0


@pytest.mark.parametrize("which", ["t1", "t2"])
def test_user_features_predate_cutoff(pipeline, spark, which):
    """User history and last activity come only from ratings before the cutoff."""
    users, cut = feats(pipeline, spark, which, "users")
    assert users.where((F.col("last_ts") >= cut) | (F.col("history_max_ts") >= cut)).count() == 0
    assert users.where(F.size("history") > pipeline.history_len).count() == 0


@pytest.mark.parametrize("which", ["t1", "t2"])
def test_item_aggregates_match_recomputation(pipeline, spark, ratings, which):
    """Item counts, positives and mean rating equal a direct recomputation on ratings before the cutoff."""
    items, cut = feats(pipeline, spark, which, "items")
    ref = (
        ratings.where(F.col("timestamp") < cut)
        .groupBy("movieId")
        .agg(F.count("*").alias("n"), F.sum(F.col("is_pos").cast("int")).alias("p"), F.avg("rating").alias("m"))
    )
    j = items.join(ref, "movieId", "full_outer").fillna({"n": 0, "p": 0, "n_ratings": 0, "n_pos": 0})
    bad = j.where(
        (F.col("n") != F.col("n_ratings"))
        | (F.col("p") != F.col("n_pos"))
        | (F.abs(F.coalesce(F.col("m"), F.lit(0.0)) - F.coalesce(F.col("mean_rating"), F.lit(0.0))) > 1e-9)
    )
    assert bad.count() == 0
    assert abs(items.agg(F.sum("pop_q")).first()[0] - 1.0) < 1e-6


def test_new_items_have_no_train_ratings(ratings):
    """item_cohort == new means zero ratings before t1, and such items do appear in val/test."""
    train_items = ratings.where(F.col("split") == "train").select("movieId").distinct()
    new_items = ratings.where(F.col("item_cohort") == "new").select("movieId").distinct()
    assert new_items.count() > 0
    assert new_items.join(train_items, "movieId").count() == 0
    assert ratings.where((F.col("split") == "train") & (F.col("item_cohort") == "new")).count() == 0


def test_user_cohorts_follow_train_counts(pipeline, ratings):
    """warm: >= warm_min_train_positives train positives; new: no train ratings at all."""
    tr = ratings.where(F.col("split") == "train").groupBy("userId").agg(F.sum(F.col("is_pos").cast("int")).alias("p"))
    ev = ratings.where(F.col("split") != "train").select("userId", "user_cohort").distinct()
    j = ev.join(tr, "userId", "left")
    k = pipeline.warm_min_train_positives
    assert j.where((F.col("user_cohort") == "warm") & ~(F.col("p") >= k)).count() == 0
    assert j.where((F.col("user_cohort") == "new") & F.col("p").isNotNull()).count() == 0
    assert j.where((F.col("user_cohort") == "light") & (F.col("p").isNull() | (F.col("p") >= k))).count() == 0
