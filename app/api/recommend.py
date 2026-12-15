"""Recommendation and filter API routes for VibeFinder (Phase 8)."""

import logging
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.models.recommendation import VALID_OCCASIONS, RecommendationResponse
from app.services.guardrails import GuardedRecommendationService
from app.services.i18n import (
    contains_multilingual_dining_intent,
    is_multilingual_greeting,
    msg_t,
    normalize_language,
    translate_query_to_english_for_retrieval,
)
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
    language: str = Field(default="en", max_length=16)


class FiltersResponse(BaseModel):
    """Dataset-backed filter options returned by GET /api/filters."""

    locations: List[str] = Field(default_factory=list)
    cuisines: List[str] = Field(default_factory=list)
    min_cost: Optional[int] = None
    max_cost: Optional[int] = None


class ChatRequest(BaseModel):
    """Request payload for POST /api/chat."""

    message: str = Field(..., min_length=1, max_length=500)
    language: str = Field(default="en", max_length=16)


class ChatResponse(BaseModel):
    """Conversational response grounded in VibeFinder recommendations or help docs."""

    reply: str
    status: str = "ok"
    language: str = "en"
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


_DINING_KEYWORDS = (
    "restaurant", "restaurants", "cafe", "cafes", "bistro", "diner", "eatery",
    "food", "eat", "dine", "dining", "dinner", "lunch", "breakfast", "brunch",
    "meal", "dish", "dishes", "cuisine", "cuisines", "menu", "buffet", "thali",
    "biryani", "pizza", "pasta", "burger", "sushi", "noodles", "dosa", "idli",
    "curry", "tandoori", "dessert", "cake", "coffee", "tea", "bakery", "bar",
    "pub", "lounge", "rooftop", "candlelight", "candlelit", "cozy", "romantic",
    "quiet", "peaceful", "lively", "family", "friends", "birthday", "anniversary",
    "date", "valentine", "budget", "cheap", "affordable", "luxury", "fine dining",
    "ambience", "ambiance", "vibe", "seating", "table", "spot", "spots", "place",
    "places", "hangout", "indian", "italian", "chinese", "andhra", "continental",
    "mexican", "thai", "mughlai", "seafood", "vegan", "veg", "non-veg",
    "bangalore", "bengaluru", "koramangala", "indiranagar", "banashankari",
    "jayanagar", "whitefield", "hsr", "btm", "mg road",
)

_OUT_OF_DOMAIN_PATTERNS = (
    re.compile(r"\b(?:capital of|weather|forecast|president|prime minister|news|cricket|football|movie|song|lyrics)\b", re.IGNORECASE),
    re.compile(r"\b(?:python|javascript|java|html|css|sql|code|programming|algorithm|debug|compile)\b", re.IGNORECASE),
    re.compile(r"\b(?:equation|calculate|homework|essay|poem|story|translate|define|meaning of)\b", re.IGNORECASE),
    re.compile(r"\b(?:tell me a joke|who is|what is the|how to install|bitcoin|crypto|stock price)\b", re.IGNORECASE),
)


def _is_out_of_domain_query(
    query: str,
    occasion: Optional[str] = None,
    filters: Optional[Any] = None,
) -> bool:
    """Return True when the query is clearly unrelated to restaurant discovery."""
    if occasion and str(occasion).strip():
        return False
    if filters is not None:
        if getattr(filters, "location", None) or getattr(filters, "cuisine", None) or getattr(filters, "max_cost", None) is not None or getattr(filters, "min_rating", None) is not None:
            return False

    cleaned = (query or "").strip()
    if not cleaned:
        return False

    low = cleaned.lower()
    if any(kw in low for kw in _DINING_KEYWORDS) or contains_multilingual_dining_intent(cleaned):
        return False

    if any(pat.search(cleaned) for pat in _OUT_OF_DOMAIN_PATTERNS):
        return True

    if re.fullmatch(r"[\d\W_]+", cleaned):
        return True
    if " " not in cleaned and len(cleaned) >= 4 and not re.search(r"[aeiouy]", low):
        return True

    return False


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend_restaurants(
    payload: RecommendRequest,
    request: Request,
) -> RecommendationResponse:
    """Retrieve semantic evidence from ChromaDB and return up to 3 guarded recommendations."""
    lang = normalize_language(payload.language)
    if _is_out_of_domain_query(payload.query, payload.occasion, payload.filters):
        return RecommendationResponse(
            status="insufficient_evidence",
            user_query=payload.query,
            occasion=payload.occasion,
            recommendations=[],
            vibe_rescue=None,
            insufficient_evidence_reason=msg_t(lang, "out_of_domain"),
        )

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    retriever = _get_retriever(request, settings)
    guarded_service = _get_guarded_service(request, settings)
    retrieval_query = translate_query_to_english_for_retrieval(payload.query, lang, settings=settings)

    try:
        retrieval_response = retriever.retrieve(
            query=retrieval_query,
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

    try:
        resp = guarded_service.recommend(
            user_query=payload.query,
            occasion=payload.occasion,
            retrieval_response=retrieval_response,
            language=lang,
        )
    except TypeError:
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


_GREETING_GROUPS: List[tuple[re.Pattern[str], tuple[str, ...]]] = [
    (
        re.compile(r"^(?:hi+|hey+|hey\s+there|hi\s+there|hi\s+bro|hiya|yo)$", re.IGNORECASE),
        (
            "Hey there! 👋 Welcome to VibeFinder! Looking for a place to celebrate, enjoy a cozy dinner, or discover something new? Let's find a spot that matches your vibe! ✨",
            "Hi! 😊 Glad you're here! Tell me what kind of dining experience you're craving, and we'll find a great spot.",
            "Hey! ✨ Ready to explore some wonderful places to eat? Share your mood, occasion, or favorite cuisine whenever you're ready!",
        ),
    ),
    (
        re.compile(r"^(?:hello+|hello\s+there)$", re.IGNORECASE),
        (
            "Hello! 😊 So happy to have you here! Tell me what kind of dining experience you're in the mood for, and I'll help you discover the perfect place.",
            "Hello there! 👋 Welcome to VibeFinder! Are you planning a special outing or looking for a relaxed meal today?",
        ),
    ),
    (
        re.compile(r"^(?:(?:hi+|hello+|hey+),?\s+)?good\s+morning$", re.IGNORECASE),
        (
            "Good morning! ☀️ Hope your day starts with something delicious! Are we planning a special outing or just exploring some lovely places to eat?",
            "Good morning! ☕ Ready to discover a great spot for brunch, lunch, or dinner plans later? Tell me what you're in the mood for!",
        ),
    ),
    (
        re.compile(r"^(?:(?:hi+|hello+|hey+),?\s+)?good\s+afternoon$", re.IGNORECASE),
        (
            "Good afternoon! 🌤️ Craving a cozy lunch spot or planning tonight's dinner? Let me know what kind of vibe you're after!",
            "Good afternoon! 😊 Looking for a great meal or a special place to unwind today?",
        ),
    ),
    (
        re.compile(r"^(?:(?:hi+|hello+|hey+),?\s+)?good\s+evening$", re.IGNORECASE),
        (
            "Good evening! 🌙 Looking for a warm candlelit dinner, a lively hangout, or something delicious nearby? Tell me your vibe!",
            "Good evening! ✨ Planning a relaxing dinner or a celebration tonight? I'd love to help you find the right spot.",
        ),
    ),
    (
        re.compile(
            r"^(?:(?:hi+|hello+|hey+|hey\s+there)[,!.\s]+)?(?:how\s+are\s+(?:you|u)(?:\s+doing)?|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up)$",
            re.IGNORECASE,
        ),
        (
            "I'm doing great and ready to find you some amazing dining spots! 😄 How about you? What kind of food experience are we looking for today?",
            "Doing wonderfully, thanks for asking! 😊 What kind of dining vibe or cuisine sounds good to you today?",
        ),
    ),
]
_greeting_turn_counter: Dict[int, int] = {}


def _detect_greeting_reply(message: str) -> Optional[str]:
    """Return a warm conversational reply for standalone greetings/small talk, or None."""
    cleaned = re.sub(r"[!?.\s]+$", "", message.strip())
    if not cleaned:
        return None
    for idx, (pattern, replies) in enumerate(_GREETING_GROUPS):
        if pattern.match(cleaned):
            turn = _greeting_turn_counter.get(idx, 0)
            _greeting_turn_counter[idx] = turn + 1
            return replies[turn % len(replies)]
    return None


@router.post("/chat", response_model=ChatResponse)
async def chat_with_vibefinder(
    payload: ChatRequest,
    request: Request,
) -> ChatResponse:
    """Answer restaurant, occasion, review, or usage questions by reusing existing services."""
    lang = normalize_language(payload.language)
    msg = payload.message.strip()
    low = msg.lower()

    greeting_reply = _detect_greeting_reply(msg)
    if greeting_reply is not None or is_multilingual_greeting(msg):
        return ChatResponse(
            status="greeting",
            language=lang,
            reply=greeting_reply if (lang == "en" and greeting_reply) else msg_t(lang, "greeting"),
        )

    if low == "help" or any(k in low for k in _HELP_KEYWORDS):
        return ChatResponse(
            status="help",
            language=lang,
            reply=(
                (
                    "I can help you discover restaurants by vibe, cuisine, occasion, budget, or location! "
                    "Just ask something like 'quiet North Indian dinner in Banashankari under 800' or "
                    "'best spot for a birthday celebration'. You can also use the Occasion Explorer, "
                    "Mood cards, and Filter bar on the page."
                )
                if lang == "en"
                else msg_t(lang, "help")
            ),
        )

    if _is_out_of_domain_query(msg):
        return ChatResponse(
            status="out_of_domain",
            language=lang,
            reply=msg_t(lang, "out_of_domain"),
            recommendations=[],
        )

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    retriever = _get_retriever(request, settings)

    # Route multi-aspect comparison queries through Multi-Agent Review Intelligence
    from app.agents.coordinator import CoordinatorAgent
    from app.models.agentic import AgenticRecommendRequest
    from app.services.agent_orchestrator import AgentOrchestrator

    plan = CoordinatorAgent().create_plan(query=msg, language=lang, settings=settings)
    if plan.is_comparison_query:
        db_path = Path(getattr(request.app.state, "sqlite_db_path", "data/processed/vibefinder.db"))
        orch = getattr(request.app.state, "agent_orchestrator", None) or AgentOrchestrator(
            retriever=retriever,
            settings=settings,
            sqlite_db_path=db_path,
        )
        agentic_resp = orch.run(AgenticRecommendRequest(query=msg, occasion=plan.occasion, top_k=3, language=lang))
        if agentic_resp.status == "no_matches":
            return ChatResponse(
                status="insufficient_evidence",
                language=lang,
                reply=agentic_resp.message or msg_t(lang, "no_matches"),
                recommendations=[],
            )
        if agentic_resp.status == "success" and agentic_resp.restaurants:
            agent_recs: List[Dict[str, Any]] = []
            lines = [msg_t(lang, "chat_cmp_intro")]
            for r in agentic_resp.restaurants:
                lines.append(f"• {r.name} — {r.explanation}")
                agent_recs.append(
                    {
                        "restaurant_id": r.restaurant_id,
                        "restaurant_name": r.name,
                        "rating": r.rating,
                        "cost": r.cost,
                        "cuisine": r.cuisine,
                        "location": r.location,
                        "address": r.address,
                        "positive_evidence": r.positive_findings[0] if r.positive_findings else r.explanation,
                        "negative_evidence": r.negative_findings[0] if r.negative_findings else None,
                        "food_score": r.food_score,
                        "ambience_score": r.ambience_score,
                        "service_score": r.service_score,
                        "value_score": r.value_score,
                        "confidence": r.confidence,
                        "explanation": r.explanation,
                    }
                )
            return ChatResponse(
                status="ok",
                language=lang,
                reply="\n".join(lines),
                recommendations=agent_recs,
            )

    guarded_service = _get_guarded_service(request, settings)
    occasion = _detect_occasion_from_message(msg)
    retrieval_query = plan.retrieval_query or translate_query_to_english_for_retrieval(msg, lang, settings=settings)

    try:
        retrieval_response = retriever.retrieve(
            query=retrieval_query,
            occasion=occasion,
            top_k=3,
            overfetch_k=50,
            min_similarity=settings.SIMILARITY_THRESHOLD,
        )
    except CollectionNotFoundError:
        return ChatResponse(
            status="error",
            language=lang,
            reply="The restaurant search index is temporarily unavailable. Please try again shortly.",
        )

    try:
        rec_resp = guarded_service.recommend(
            user_query=msg,
            occasion=occasion,
            retrieval_response=retrieval_response,
            language=lang,
        )
    except TypeError:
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
        compact_recs.append(rec.model_dump(exclude={"source_chunk_ids"}))

    if rec_resp.status == "fallback":
        lines.append("(Generated using deterministic dataset evidence while AI summary was unavailable.)")

    return ChatResponse(
        status=rec_resp.status,
        reply="\n".join(lines),
        recommendations=compact_recs,
    )
