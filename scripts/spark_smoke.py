"""Phase 0 smoke test, run inside the Spark container: write partitioned Parquet into data/_smoke."""

import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder.master("local[*]")
    .appName("smoke")
    .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
df = spark.range(100_000).withColumn("year", (F.col("id") % 5 + 2015).cast("int"))
df.write.mode("overwrite").partitionBy("year").parquet("data/_smoke")
print(
    "spark",
    spark.version,
    "java",
    spark.sparkContext._jvm.System.getProperty("java.version"),
    "rows",
    spark.read.parquet("data/_smoke").count(),
)
spark.stop()
