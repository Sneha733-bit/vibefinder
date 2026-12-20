"""FastAPI application factory and entrypoint for VibeFinder."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.agentic import router as agentic_router
from app.api.feedback import router as feedback_router
from app.api.health import router as health_router
from app.api.recommend import router as recommend_router
from app.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers

logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Lightweight startup/shutdown lifecycle (no eager model/index rebuilds at startup)."""
    settings: Settings = app.state.settings
    logger.info(
        "Starting %s v%s (env=%s, dataset=%s[%s])",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.APP_ENV,
        settings.DATASET_ID,
        settings.DATASET_SPLIT,
    )
    yield
    logger.info("Shutting down %s", settings.APP_NAME)


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    application = FastAPI(
        title=resolved_settings.APP_NAME,
        version=resolved_settings.APP_VERSION,
        description="AI-powered restaurant discovery based on dining experience and occasion.",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(recommend_router)
    application.include_router(agentic_router)
    application.include_router(feedback_router)

    if FRONTEND_DIR.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="static",
        )

        @application.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            """Serve the VibeFinder single-page frontend."""
            index_file = FRONTEND_DIR / "index.html"
            return FileResponse(index_file)

    return application


app = create_app()
