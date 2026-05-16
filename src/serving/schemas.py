"""Pydantic request/response models for the FastAPI serving layer."""
from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel, Field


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
    prior_approval_rate: Optional[float] = Field(default=0.8, ge=0.0, le=1.0, examples=[0.87])

    model_config = {
        "json_schema_extra": {
            "example": {
                "merchant_name": "Amazon Marketplace",
                "description": "online retail purchase electronics",
                "amount": 149.99,
                "currency": "USD",
                "network": "visa",
                "issuer_id": "issuer_042",
                "hour_of_day": 14,
                "day_of_week": 2,
                "retry_count": 0,
                "prior_approval_rate": 0.87,
            }
        }
    }


class PredictionResponse(BaseModel):
    best_action: str
    best_prob: float
    all_action_probs: Dict[str, float]
    max_fraud_sim: float
    mean_fraud_sim: float
    embedding_dim: int = 32


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str = "0.1.0"
