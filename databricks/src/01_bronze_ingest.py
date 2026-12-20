"""
Databricks Lakehouse — Layer 1 (Bronze): Raw Stroke & TT4D 3D Telemetry Ingestion
==================================================================================
Ingests raw exported match stroke JSONs (`sota_clips_manifest.json`, active-learning
`tt_lp_lora_active_learning_v1` exports, and `TT4D` singles benchmark JSON) into
Unity Catalog Delta tables with explicit schema enforcement & ingestion timestamps.
"""

from __future__ import annotations

import argparse
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

STROKE_SCHEMA = StructType(
    [
        StructField("event_id", StringType(), False),
        StructField("match_id", StringType(), False),
        StructField("video_id", StringType(), True),
        StructField("set_number", IntegerType(), True),
        StructField("frame_idx", IntegerType(), True),
        StructField("player_side", StringType(), True),
        StructField("wing", StringType(), True),
        StructField("technique", StringType(), True),
        StructField("outcome", StringType(), True),
        StructField("wing_conf", DoubleType(), True),
        StructField("tech_conf", DoubleType(), True),
        StructField("conformal_set_size", IntegerType(), True),
        StructField("wrist_conf", DoubleType(), True),
        StructField("source", StringType(), True),
    ]
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="tt_lakehouse")
    parser.add_argument("--source_volume", default="/Volumes/tt_lakehouse/bronze/raw_uploads")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("tt-bronze-ingest").getOrCreate()
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {args.catalog}.bronze")

    raw_df = (
        spark.read.schema(STROKE_SCHEMA)
        .option("multiLine", True)
        .json(f"{args.source_volume}/strokes/*.json")
        .withColumn("ingested_at_utc", F.current_timestamp())
    )

    (
        raw_df.write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(f"{args.catalog}.bronze.raw_strokes")
    )
    print(f"Bronze ingest complete -> {args.catalog}.bronze.raw_strokes")


if __name__ == "__main__":
    main()
