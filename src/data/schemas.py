from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

try:
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        IntegerType,
        LongType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    SPARK_TRANSACTION_SCHEMA = StructType(
        [
            StructField("transaction_id", StringType(), False),
            StructField("timestamp", TimestampType(), False),
            StructField("merchant_id", StringType(), False),
            StructField("merchant_name", StringType(), False),
            StructField("description", StringType(), True),
            StructField("amount", DoubleType(), False),
            StructField("currency", StringType(), False),
            StructField("network", StringType(), False),
            StructField("issuer_id", StringType(), False),
            StructField("hour_of_day", IntegerType(), False),
            StructField("day_of_week", IntegerType(), False),
            StructField("retry_count", IntegerType(), False),
            StructField("prior_approval_rate", DoubleType(), True),
            StructField("action", StringType(), False),
            StructField("approved", IntegerType(), False),
        ]
    )
except ImportError:
    SPARK_TRANSACTION_SCHEMA = None  # type: ignore[assignment]


class TransactionRequest(BaseModel):
    merchant_name: str = Field(..., examples=["ACME Electronics"])
    description: str = Field(..., examples=["online purchase laptop accessories"])
    amount: float = Field(..., gt=0, examples=[149.99])
    currency: str = Field(default="USD", examples=["USD"])
    network: str = Field(..., examples=["visa"])
    issuer_id: str = Field(..., examples=["issuer_042"])
    hour_of_day: int = Field(..., ge=0, le=23, examples=[14])
    day_of_week: int = Field(..., ge=0, le=6, examples=[2])
    retry_count: int = Field(default=0, ge=0, examples=[0])
    prior_approval_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0, examples=[0.87])


class ActionProbabilities(BaseModel):
    direct: float
    fallback_a: float
    fallback_b: float
    retry_with_delay: float


class PredictionResponse(BaseModel):
    best_action: str
    best_prob: float
    all_action_probs: ActionProbabilities
    max_fraud_sim: float
    mean_fraud_sim: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
