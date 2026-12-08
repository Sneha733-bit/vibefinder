"""Recommendation and filter API routes for VibeFinder (Phase 8)."""

import logging
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.models.recommendation import VALID_OCCASIONS, RecommendationResponse
from app.services.guardrails import GuardedRecommendationService
from app.services.retrieval_service import (
    CollectionNotFoundError,
    FilterValidationError,
    RetrievalFilters,
    SemanticRetriever,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["recommendations"])


class RecommendRequest(BaseModel):
    """Request payload for POST /api/recommend."""

    query: str = Field(default="", max_length=500)
    occasion: Optional[str] = Field(default=None, max_length=100)
    filters: Optional[RetrievalFilters] = None
    top_k: int = Field(default=3, ge=1, le=5)


class FiltersResponse(BaseModel):
    """Dataset-backed filter options returned by GET /api/filters."""

    locations: List[str] = Field(default_factory=list)
    cuisines: List[str] = Field(default_factory=list)
    min_cost: Optional[int] = None
    max_cost: Optional[int] = None


class ChatRequest(BaseModel):
    """Request payload for POST /api/chat."""

    message: str = Field(..., min_length=1, max_length=500)


class ChatResponse(BaseModel):
    """Conversational response grounded in VibeFinder recommendations or help docs."""

    reply: str
    status: str = "ok"
    recommendations: List[Dict[str, Any]] = Field(default_factory=list)


def load_dataset_filters(db_path: Path) -> FiltersResponse:
    """Query distinct locations, top cuisines, and cost range from SQLite in read-only mode."""
    if not db_path.exists():
        return FiltersResponse()

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.execute("PRAGMA cache_size = -2000;")
        loc_rows = conn.execute(
            "SELECT DISTINCT location FROM restaurants WHERE location IS NOT NULL AND TRIM(location) != '' ORDER BY location ASC LIMIT 120"
        ).fetchall()
        locations = [str(r[0]) for r in loc_rows]

        cuisine_counts: Dict[str, int] = {}
        for (raw_cuisines,) in conn.execute(
            "SELECT cuisines FROM restaurants WHERE cuisines IS NOT NULL AND TRIM(cuisines) != ''"
        ):
            for part in str(raw_cuisines).split(","):
                c = part.strip()
                if c:
                    cuisine_counts[c] = cuisine_counts.get(c, 0) + 1
        top_cuisines = [
            k for k, _ in sorted(cuisine_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:40]
        ]

        cost_row = conn.execute(
            "SELECT MIN(approx_cost_num), MAX(approx_cost_num) FROM restaurants WHERE approx_cost_num IS NOT NULL AND approx_cost_num > 0"
        ).fetchone()
        min_cost = int(cost_row[0]) if cost_row and cost_row[0] is not None else None
        max_cost = int(cost_row[1]) if cost_row and cost_row[1] is not None else None

        return FiltersResponse(
            locations=locations,
            cuisines=top_cuisines,
            min_cost=min_cost,
            max_cost=max_cost,
        )
    except sqlite3.Error as exc:
        logger.warning("Failed to read filters from SQLite: %s", exc)
        return FiltersResponse()
    finally:
        conn.close()


def _get_retriever(request: Request, settings: Settings) -> SemanticRetriever:
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is None:
        retriever = SemanticRetriever(
            chroma_dir=Path(settings.CHROMA_DB_DIR),
            collection_name=settings.CHROMA_COLLECTION_NAME,
        )
        request.app.state.retriever = retriever
    return retriever


def _get_guarded_service(request: Request, settings: Settings) -> GuardedRecommendationService:
    svc = getattr(request.app.state, "guarded_service", None)
    if svc is None:
        svc = GuardedRecommendationService(settings=settings)
        request.app.state.guarded_service = svc
    return svc


def enrich_locations_from_sqlite(
    response: RecommendationResponse,
    db_path: Path,
) -> RecommendationResponse:
    """Enrich recommendations, hidden gem, and rescue alternatives with verified SQLite address/city.

    Coordinates (`latitude`, `longitude`) are never fabricated and remain None unless
    verified columns exist.
    """
    if not db_path.exists():
        return response

    target_ids: set[str] = {r.restaurant_id for r in response.recommendations}
    if response.hidden_gem:
        target_ids.add(response.hidden_gem.restaurant_id)
    if response.vibe_rescue:
        target_ids.update(a.restaurant_id for a in response.vibe_rescue.alternatives)

    if not target_ids:
        return response

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        placeholders = ",".join("?" for _ in target_ids)
        rows = conn.execute(
            f"SELECT restaurant_id, address, location, listed_in_city FROM restaurants WHERE restaurant_id IN ({placeholders})",
            tuple(target_ids),
        ).fetchall()
        loc_map = {
            str(r[0]): {"address": r[1], "location": r[2], "listed_in_city": r[3]}
            for r in rows
        }
    except sqlite3.Error as exc:
        logger.warning("Failed to enrich locations from SQLite: %s", exc)
        return response
    finally:
        conn.close()

    for rec in response.recommendations:
        info = loc_map.get(rec.restaurant_id)
        if not info:
            continue
        if rec.address is None and info["address"]:
            rec.address = info["address"]
        if rec.location is None and info["location"]:
            rec.location = info["location"]
        if rec.listed_in_city is None and info["listed_in_city"]:
            rec.listed_in_city = info["listed_in_city"]
        if rec.vibe_dna:
            if rec.vibe_dna.address is None and info["address"]:
                rec.vibe_dna.address = info["address"]
            if rec.vibe_dna.location is None and info["location"]:
                rec.vibe_dna.location = info["location"]
            if rec.vibe_dna.listed_in_city is None and info["listed_in_city"]:
                rec.vibe_dna.listed_in_city = info["listed_in_city"]

    if response.hidden_gem:
        info = loc_map.get(response.hidden_gem.restaurant_id)
        if info:
            if response.hidden_gem.address is None and info["address"]:
                response.hidden_gem.address = info["address"]
            if response.hidden_gem.location is None and info["location"]:
                response.hidden_gem.location = info["location"]
            if response.hidden_gem.listed_in_city is None and info["listed_in_city"]:
                response.hidden_gem.listed_in_city = info["listed_in_city"]

    if response.vibe_rescue:
        for alt in response.vibe_rescue.alternatives:
            info = loc_map.get(alt.restaurant_id)
            if info:
                if alt.address is None and info["address"]:
                    alt.address = info["address"]
                if alt.location is None and info["location"]:
                    alt.location = info["location"]
                if alt.listed_in_city is None and info["listed_in_city"]:
                    alt.listed_in_city = info["listed_in_city"]

    return response


@router.get("/filters", response_model=FiltersResponse)
async def get_filters(request: Request) -> FiltersResponse:
    """Return available location, cuisine, and cost filters backed by SQLite."""
    cached = getattr(request.app.state, "filters_cache", None)
    if cached is not None:
        return cached
    db_path = Path(getattr(request.app.state, "sqlite_db_path", "data/processed/vibefinder.db"))
    filters = load_dataset_filters(db_path)
    request.app.state.filters_cache = filters
    return filters


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend_restaurants(
    payload: RecommendRequest,
    request: Request,
) -> RecommendationResponse:
    """Retrieve semantic evidence from ChromaDB and return up to 3 guarded recommendations."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    retriever = _get_retriever(request, settings)
    guarded_service = _get_guarded_service(request, settings)

    try:
        retrieval_response = retriever.retrieve(
            query=payload.query,
            occasion=payload.occasion,
            filters=payload.filters,
            top_k=5,
            overfetch_k=60,
            min_similarity=settings.SIMILARITY_THRESHOLD,
        )
    except FilterValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except CollectionNotFoundError as exc:
        logger.error("Vector store unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Restaurant search index is currently unavailable. Please try again later.",
        ) from exc

    resp = guarded_service.recommend(
        user_query=payload.query,
        occasion=payload.occasion,
        retrieval_response=retrieval_response,
    )
    db_path = Path(getattr(request.app.state, "sqlite_db_path", "data/processed/vibefinder.db"))
    return enrich_locations_from_sqlite(resp, db_path)


_HELP_KEYWORDS = (
    "how to use",
    "how do i use",
    "help me use",
    "what can you do",
    "how does vibefinder work",
    "what filters",
    "what occasions",
)


def _detect_occasion_from_message(message: str) -> Optional[str]:
    low = message.lower()
    for occ in VALID_OCCASIONS:
        if occ.lower() in low:
            return occ
    if "romantic" in low or "date" in low:
        return "Date night"
    if "family" in low:
        return "Family outing"
    if "friends" in low or "meetup" in low:
        return "Friends' meetup"
    if "vacation" in low or "trip" in low:
        return "Vacation / Trip"
    if "business" in low:
        return "Business meeting"
    return None


@router.post("/chat", response_model=ChatResponse)
async def chat_with_vibefinder(
    payload: ChatRequest,
    request: Request,
) -> ChatResponse:
    """Answer restaurant, occasion, review, or usage questions by reusing existing services."""
    msg = payload.message.strip()
    low = msg.lower()

    if low in ("help", "hi", "hello", "hey") or any(k in low for k in _HELP_KEYWORDS):
        return ChatResponse(
            status="help",
            reply=(
                "I can help you discover restaurants by vibe, cuisine, occasion, budget, or location! "
                "Just ask something like 'quiet North Indian dinner in Banashankari under 800' or "
                "'best spot for a birthday celebration'. You can also use the Occasion Explorer, "
                "Mood cards, and Filter bar on the page."
            ),
        )

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    retriever = _get_retriever(request, settings)
    guarded_service = _get_guarded_service(request, settings)
    occasion = _detect_occasion_from_message(msg)

    try:
        retrieval_response = retriever.retrieve(
            query=msg,
            occasion=occasion,
            top_k=3,
            overfetch_k=50,
            min_similarity=settings.SIMILARITY_THRESHOLD,
        )
    except CollectionNotFoundError:
        return ChatResponse(
            status="error",
            reply="The restaurant search index is temporarily unavailable. Please try again shortly.",
        )

    rec_resp = guarded_service.recommend(
        user_query=msg,
        occasion=occasion,
        retrieval_response=retrieval_response,
    )
    db_path = Path(getattr(request.app.state, "sqlite_db_path", "data/processed/vibefinder.db"))
    rec_resp = enrich_locations_from_sqlite(rec_resp, db_path)

    if not rec_resp.recommendations:
        alts = rec_resp.vibe_rescue.alternatives if rec_resp.vibe_rescue else []
        if alts:
            lines = [
                f"I couldn't find a strong match, but here are {len(alts)} closest option(s) from dataset reviews:"
            ]
            for a in alts[:3]:
                r_txt = f"{a.rating}★" if a.rating is not None else "Not rated"
                lines.append(f"• {a.restaurant_name} ({a.location or 'Area N/A'}, {r_txt}) — {a.mismatch_explanation}")
            return ChatResponse(status="vibe_rescue", reply="\n".join(lines))

        reason = rec_resp.insufficient_evidence_reason or "I couldn't find enough restaurant review evidence for that."
        return ChatResponse(
            status="insufficient_evidence",
            reply=f"{reason} Try asking about a cuisine, occasion (like Birthday or Date night), or area.",
        )

    lines = ["Here are the top evidence-grounded matches I found:"]
    compact_recs: List[Dict[str, Any]] = []
    for rec in rec_resp.recommendations[:3]:
        rating_txt = f"{rec.rating}★" if rec.rating is not None else "Not rated"
        cost_txt = f"₹{rec.cost} for two" if rec.cost is not None else "Cost N/A"
        loc_txt = rec.address or rec.location or "Location N/A"
        lines.append(f"• {rec.restaurant_name} ({rating_txt}, {cost_txt}) — {loc_txt}. {rec.match_reason}")
        compact_recs.append(
            {
                "restaurant_id": rec.restaurant_id,
                "restaurant_name": rec.restaurant_name,
                "rating": rec.rating,
                "cost": rec.cost,
                "location": rec.location,
                "address": rec.address,
            }
        )

    if rec_resp.status == "fallback":
        lines.append("(Generated using deterministic dataset evidence while AI summary was unavailable.)")

    return ChatResponse(
        status=rec_resp.status,
        reply="\n".join(lines),
        recommendations=compact_recs,
    )
