"""
Databricks Lakehouse — Layer 3 (Gold): Coaching KPI Marts & Active-Learning Priority Queue
===========================================================================================
Builds two coach-facing Gold Delta tables directly backing analytics dashboards and
the 50-stroke `LP-LoRA` club adaptation queue:
  1. `gold.player_stroke_kpis` — Empirical-Bayes Beta(3,3) win/UE shrinkage + low-sample refusal flag (`n < 5`)
  2. `gold.conformal_review_queue` — Prioritized boundary strokes (`|C| >= 2`) for 1-tap coach labeling
"""

from __future__ import annotations

import argparse
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="tt_lakehouse")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("tt-gold-coaching-marts").getOrCreate()
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {args.catalog}.gold")

    silver = spark.table(f"{args.catalog}.silver.enriched_strokes")

    # 1. Empirical-Bayes Beta(3,3) Coaching KPIs with explicit Sample-Size Refusal Gate (n < 5)
    kpis = (
        silver.groupBy("match_id", "wing", "technique")
        .agg(
            F.count("*").alias("n_strokes"),
            F.sum(F.when(F.col("outcome") == "won", 1).otherwise(0)).alias("won"),
            F.sum(F.when(F.col("outcome") == "ue", 1).otherwise(0)).alias("ue"),
            F.avg(F.when(F.col("conformal_set_size") >= 2, 1.0).otherwise(0.0)).alias("conformal_ambiguous_rate"),
        )
        .withColumn("eb_win_rate", (F.col("won") + F.lit(3.0)) / (F.col("n_strokes") + F.lit(6.0)))
        .withColumn("ue_rate", F.col("ue") / F.greatest(F.col("n_strokes"), F.lit(1)))
        .withColumn("refusal_low_sample", F.col("n_strokes") < F.lit(5))
        .withColumn("requires_conformal_hedge", F.col("conformal_ambiguous_rate") > F.lit(0.30))
    )
    kpis.write.format("delta").mode("overwrite").saveAsTable(f"{args.catalog}.gold.player_stroke_kpis")

    # 2. Active-Learning Queue for 50-Stroke Club LP-LoRA Adaptation
    al_queue = (
        silver.filter(F.col("needs_conformal_review"))
        .select(
            "event_id",
            "match_id",
            "video_id",
            "frame_idx",
            "player_side_clean",
            "wing",
            "technique",
            "wing_conf",
            "tech_conf",
            "conformal_set_size",
            "sensor_visible",
        )
        .orderBy(F.desc("conformal_set_size"), F.asc("tech_conf"))
    )
    al_queue.write.format("delta").mode("overwrite").saveAsTable(f"{args.catalog}.gold.conformal_review_queue")
    print(f"Gold marts refreshed -> {args.catalog}.gold.player_stroke_kpis & conformal_review_queue")


if __name__ == "__main__":
    main()
