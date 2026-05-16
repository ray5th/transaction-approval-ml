"""Structured feature engineering using PySpark window functions.

Features produced:
    retry_velocity          — retry count for (merchant_id, issuer_id) in 1-hour window
    merch_approval_rate_7d  — rolling 7-day approval rate per merchant
    issuer_approval_rate_7d — rolling 7-day approval rate per issuer
    network_approval_rate_30d — rolling 30-day approval rate per network
    hour_sin / hour_cos     — cyclical encoding of hour_of_day
    dow_sin / dow_cos       — cyclical encoding of day_of_week
    is_weekend              — 1 if day_of_week in {5, 6}
    merch_amount_entropy    — Shannon entropy of amount-bucket distribution per merchant
"""
from __future__ import annotations

import math
from typing import List

try:
    import pyspark.sql.functions as F
    from pyspark.sql import DataFrame, Window
    from pyspark.sql.types import DoubleType

    _SPARK_AVAILABLE = True
except ImportError:
    _SPARK_AVAILABLE = False


AMOUNT_BUCKETS = [0, 10, 50, 100, 500, 1000, 5000, float("inf")]


def _require_spark() -> None:
    if not _SPARK_AVAILABLE:
        raise ImportError("Install PySpark: pip install 'prob-txn-optimizer[spark]'")


class StructuredFeatureTransformer:
    """Chains all structured feature derivations over a Spark DataFrame."""

    def __init__(self, config: dict):
        _require_spark()
        self.retry_hours = config.get("retry_velocity_hours", 1)
        self.approval_days = config.get("approval_rate_days", 7)
        self.network_days = config.get("issuer_network_days", 30)

    def add_temporal_features(self, df: DataFrame) -> DataFrame:
        df = df.withColumn(
            "hour_sin", F.sin(2 * math.pi * F.col("hour_of_day") / 24)
        ).withColumn(
            "hour_cos", F.cos(2 * math.pi * F.col("hour_of_day") / 24)
        ).withColumn(
            "dow_sin", F.sin(2 * math.pi * F.col("day_of_week") / 7)
        ).withColumn(
            "dow_cos", F.cos(2 * math.pi * F.col("day_of_week") / 7)
        ).withColumn(
            "is_weekend", F.when(F.col("day_of_week") >= 5, 1).otherwise(0)
        )
        return df

    def add_retry_velocity(self, df: DataFrame) -> DataFrame:
        """Count retries for (merchant_id, issuer_id) within the preceding hour."""
        secs = self.retry_hours * 3600
        ts_ms = F.col("timestamp").cast("long")
        window = (
            Window.partitionBy("merchant_id", "issuer_id")
            .orderBy(ts_ms)
            .rangeBetween(-secs, -1)
        )
        df = df.withColumn(
            "retry_velocity", F.count("transaction_id").over(window).cast("int")
        )
        return df

    def add_approval_rate_priors(self, df: DataFrame) -> DataFrame:
        """Rolling approval rates per merchant, issuer, and network."""
        secs_7d = self.approval_days * 86_400
        secs_30d = self.network_days * 86_400
        ts_ms = F.col("timestamp").cast("long")

        merch_w = (
            Window.partitionBy("merchant_id")
            .orderBy(ts_ms)
            .rangeBetween(-secs_7d, -1)
        )
        issuer_w = (
            Window.partitionBy("issuer_id")
            .orderBy(ts_ms)
            .rangeBetween(-secs_7d, -1)
        )
        network_w = (
            Window.partitionBy("network")
            .orderBy(ts_ms)
            .rangeBetween(-secs_30d, -1)
        )

        df = (
            df.withColumn(
                "merch_approval_rate_7d",
                F.avg(F.col("approved").cast("double")).over(merch_w),
            )
            .withColumn(
                "issuer_approval_rate_7d",
                F.avg(F.col("approved").cast("double")).over(issuer_w),
            )
            .withColumn(
                "network_approval_rate_30d",
                F.avg(F.col("approved").cast("double")).over(network_w),
            )
        )
        return df

    def add_entropy_features(self, df: DataFrame) -> DataFrame:
        """Shannon entropy of amount-bucket distribution per merchant over 14 days."""

        @F.udf(DoubleType())
        def _bucket(amount: float) -> int:
            for i, bound in enumerate(AMOUNT_BUCKETS[1:], 1):
                if amount < bound:
                    return i - 1
            return len(AMOUNT_BUCKETS) - 2

        # Assign bucket, then compute entropy via aggregation + window join
        df = df.withColumn("_amount_bucket", _bucket(F.col("amount")))

        secs_14d = 14 * 86_400
        ts_ms = F.col("timestamp").cast("long")
        bucket_window = (
            Window.partitionBy("merchant_id", "_amount_bucket")
            .orderBy(ts_ms)
            .rangeBetween(-secs_14d, -1)
        )
        total_window = (
            Window.partitionBy("merchant_id")
            .orderBy(ts_ms)
            .rangeBetween(-secs_14d, -1)
        )

        df = df.withColumn(
            "_bucket_count", F.count("transaction_id").over(bucket_window)
        ).withColumn(
            "_total_count", F.count("transaction_id").over(total_window)
        )

        @F.udf(DoubleType())
        def _partial_entropy(bucket_cnt: int, total_cnt: int) -> float:
            if total_cnt == 0 or bucket_cnt == 0:
                return 0.0
            p = bucket_cnt / total_cnt
            return float(-p * math.log(p + 1e-12))

        df = df.withColumn(
            "_partial_entropy",
            _partial_entropy(F.col("_bucket_count"), F.col("_total_count")),
        )

        entropy_window = (
            Window.partitionBy("merchant_id")
            .orderBy(ts_ms)
            .rangeBetween(-secs_14d, -1)
        )
        df = df.withColumn(
            "merch_amount_entropy",
            F.sum("_partial_entropy").over(entropy_window),
        ).drop("_amount_bucket", "_bucket_count", "_total_count", "_partial_entropy")

        return df

    def add_action_dummies(self, df: DataFrame) -> DataFrame:
        actions: List[str] = ["direct", "fallback_a", "fallback_b", "retry_with_delay"]
        for a in actions:
            df = df.withColumn(
                f"action_{a}", F.when(F.col("action") == a, 1).otherwise(0)
            )
        return df

    def add_log_amount(self, df: DataFrame) -> DataFrame:
        return df.withColumn("log_amount", F.log1p(F.col("amount")))

    def transform(self, df: DataFrame) -> DataFrame:
        df = self.add_temporal_features(df)
        df = self.add_retry_velocity(df)
        df = self.add_approval_rate_priors(df)
        df = self.add_entropy_features(df)
        df = self.add_action_dummies(df)
        df = self.add_log_amount(df)
        # Fill nulls introduced by window functions on early rows
        null_fill = {
            "retry_velocity": 0,
            "merch_approval_rate_7d": 0.8,
            "issuer_approval_rate_7d": 0.8,
            "network_approval_rate_30d": 0.8,
            "merch_amount_entropy": 0.0,
        }
        df = df.fillna(null_fill)
        return df
