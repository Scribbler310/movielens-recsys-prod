"""One place to build the SparkSession, so every job uses UTC and the same memory settings."""

import os

from pyspark.sql import SparkSession


def get_spark(app: str) -> SparkSession:
    spark = (
        SparkSession.builder.master(os.environ.get("SPARK_MASTER", "local[*]"))
        .appName(app)
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "48"))
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        # deep stacks print in full, so an intermittent StackOverflowError shows its caller (TROUBLESHOOTING T16)
        .config("spark.driver.extraJavaOptions", "-XX:MaxJavaStackTraceDepth=20000")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
