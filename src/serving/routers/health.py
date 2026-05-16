from fastapi import APIRouter, Request
from src.serving.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=hasattr(request.app.state, "bundle"),
    )


@router.get("/readiness", response_model=HealthResponse)
def readiness(request: Request) -> HealthResponse:
    loaded = hasattr(request.app.state, "bundle") and request.app.state.bundle is not None
    return HealthResponse(
        status="ready" if loaded else "not_ready",
        model_loaded=loaded,
    )
