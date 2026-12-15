"""FastAPI router for Multi-Agent Review Intelligence (POST /api/agentic/recommend)."""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status

from app.config import Settings, get_settings
from app.models.agentic import AgenticRecommendRequest, AgenticRecommendResponse
from app.services.agent_orchestrator import AgentOrchestrator
from app.services.retrieval_service import SemanticRetriever

router = APIRouter(prefix="/api/agentic", tags=["agentic"])


def _get_orchestrator(request: Request, settings: Settings) -> AgentOrchestrator:
    orch = getattr(request.app.state, "agent_orchestrator", None)
    if orch is None:
        retriever = getattr(request.app.state, "retriever", None)
        if retriever is None:
            retriever = SemanticRetriever(
                chroma_dir=Path(settings.CHROMA_DB_DIR),
                collection_name=settings.CHROMA_COLLECTION_NAME,
            )
            request.app.state.retriever = retriever
        db_path = Path(getattr(request.app.state, "sqlite_db_path", "data/processed/vibefinder.db"))
        orch = AgentOrchestrator(
            retriever=retriever,
            settings=settings,
            sqlite_db_path=db_path,
        )
        request.app.state.agent_orchestrator = orch
    return orch


@router.post("/recommend", response_model=AgenticRecommendResponse)
async def agentic_recommend(
    payload: AgenticRecommendRequest,
    request: Request,
) -> AgenticRecommendResponse:
    """Run the 7-agent review intelligence workflow on natural-language restaurant requirements."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    orchestrator = _get_orchestrator(request, settings)
    response = orchestrator.run(payload)
    if response.status == "error":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=response.message or "Multi-agent review intelligence is temporarily unavailable.",
        )
    return response
