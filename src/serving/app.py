"""FastAPI application factory.

All heavy artifacts (model, calibrator, embedder, fraud index) are loaded once
at startup and stored in app.state for zero-overhead per-request access.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.serving.model_loader import load_artifacts
from src.serving.routers.health import router as health_router
from src.serving.routers.predict import router as predict_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_artifacts()
    yield
    app.state.bundle = None


def create_app() -> FastAPI:
    app = FastAPI(
        title="Probabilistic Transaction Optimizer",
        description=(
            "Real-time payment approval optimization using NLP embeddings, "
            "XGBoost ensemble, and Bayesian calibration."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health_router, tags=["health"])
    app.include_router(predict_router, tags=["inference"])
    return app


app = create_app()
