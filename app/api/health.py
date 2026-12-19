"""Health check endpoint."""

from fastapi import APIRouter, Request

from app.config import Settings, get_settings
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Return service health and non-sensitive runtime configuration."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.APP_ENV,
        dataset_id=settings.DATASET_ID,
        dataset_split=settings.DATASET_SPLIT,
        groq_configured=settings.is_groq_configured,
        public_base_url=settings.resolved_public_base_url,
    )
