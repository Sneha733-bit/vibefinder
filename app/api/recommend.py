"""Recommendation and filter API routes for VibeFinder (Phase 8)."""

import logging
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.models.recommendation import VALID_OCCASIONS, RecommendationResponse
from app.services.cache import BoundedTTLCache, build_cache_key
from app.services.guardrails import GuardedRecommendationService
from app.services.i18n import (
    build_out_of_domain_reply,
    contains_multilingual_dining_intent,
    is_multilingual_greeting,
    msg_t,
    normalize_language,
    translate_query_to_english_for_retrieval,
)
from app.services.location_intelligence import extract_location_intent
from app.services.occasion_intelligence import detect_occasion_intent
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
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    session_id: Optional[str] = Field(default=None, max_length=64)
    occasion: Optional[str] = Field(default=None, max_length=100)
    filters: Optional[RetrievalFilters] = None


class ChatResponse(BaseModel):
    """Conversational response grounded in VibeFinder recommendations or help docs."""

    reply: str
    status: str = "ok"
    language: str = "en"
    conversation_id: Optional[str] = None
    session_id: Optional[str] = None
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
    "restaurant", "restaurants", "hotel", "hotels", "cafe", "cafes", "bistro", "diner", "eatery",
    "food", "eat", "dine", "dining", "dinner", "lunch", "breakfast", "brunch",
    "hungry", "craving", "bite", "snack", "snacks", "drinks", "thirsty", "outing", "celebrate", "celebration", "party",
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
    has_dining = (
        any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in _DINING_KEYWORDS)
        or contains_multilingual_dining_intent(cleaned)
        or extract_location_intent(cleaned) is not None
        or detect_occasion_intent(cleaned) is not None
        or bool(re.search(r"\b(?:under|below|within|max|budget)\s*(?:₹|rs\.?|inr)?\s*\d{3,5}\b", low))
    )
    if has_dining:
        return False

    return True


def _get_recommend_cache(request: Request) -> BoundedTTLCache:
    cache = getattr(request.app.state, "recommend_cache", None)
    if cache is None:
        cache = BoundedTTLCache(max_entries=128, ttl_seconds=180.0)
        request.app.state.recommend_cache = cache
    return cache


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend_restaurants(
    payload: RecommendRequest,
    request: Request,
) -> RecommendationResponse:
    """Retrieve semantic evidence from ChromaDB and return up to 3 guarded recommendations."""
    t_total = time.perf_counter()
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

    cache = _get_recommend_cache(request)
    cache_key = build_cache_key(
        "recommend",
        (payload.query or "").strip().lower(),
        (payload.occasion or "").strip().lower() or None,
        payload.filters.model_dump() if payload.filters else None,
        payload.top_k,
        lang,
    )
    cached_resp = cache.get(cache_key)
    if cached_resp is not None:
        logger.info(
            "recommend_timing status=%s total_ms=%.2f cache_hit=True lang=%s",
            cached_resp.status,
            round((time.perf_counter() - t_total) * 1000, 2),
            lang,
        )
        return cached_resp

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    retriever = _get_retriever(request, settings)
    guarded_service = _get_guarded_service(request, settings)

    t_trans = time.perf_counter()
    retrieval_query = translate_query_to_english_for_retrieval(payload.query, lang, settings=settings)
    effective_occasion = detect_occasion_intent(payload.query, payload.occasion, retrieval_query)
    explicit_loc = payload.filters.location if payload.filters else None
    effective_location = extract_location_intent(payload.query, explicit_loc, retrieval_query)
    effective_filters = payload.filters
    if effective_location and not explicit_loc:
        effective_filters = RetrievalFilters(
            location=effective_location,
            cuisine=payload.filters.cuisine if payload.filters else None,
            max_cost=payload.filters.max_cost if payload.filters else None,
            min_rating=payload.filters.min_rating if payload.filters else None,
            chunk_type=payload.filters.chunk_type if payload.filters else None,
        )
    translate_ms = round((time.perf_counter() - t_trans) * 1000, 2)

    t_ret = time.perf_counter()
    try:
        retrieval_response = retriever.retrieve(
            query=retrieval_query,
            occasion=effective_occasion,
            filters=effective_filters,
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
    retrieve_ms = round((time.perf_counter() - t_ret) * 1000, 2)

    t_rec = time.perf_counter()
    try:
        resp = guarded_service.recommend(
            user_query=payload.query,
            occasion=effective_occasion,
            retrieval_response=retrieval_response,
            language=lang,
        )
    except TypeError:
        resp = guarded_service.recommend(
            user_query=payload.query,
            occasion=effective_occasion,
            retrieval_response=retrieval_response,
        )
    recommend_ms = round((time.perf_counter() - t_rec) * 1000, 2)

    t_sql = time.perf_counter()
    db_path = Path(getattr(request.app.state, "sqlite_db_path", "data/processed/vibefinder.db"))
    enriched = enrich_locations_from_sqlite(resp, db_path)
    sqlite_ms = round((time.perf_counter() - t_sql) * 1000, 2)
    total_ms = round((time.perf_counter() - t_total) * 1000, 2)

    logger.info(
        "recommend_timing status=%s total_ms=%.2f cache_hit=False translate_ms=%.2f retrieve_ms=%.2f recommend_ms=%.2f sqlite_ms=%.2f lang=%s",
        enriched.status,
        total_ms,
        translate_ms,
        retrieve_ms,
        recommend_ms,
        sqlite_ms,
        lang,
    )
    cache.set(cache_key, enriched)
    return enriched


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


_AFFIRMATIVE_RE = re.compile(
    r"^(?:yes(?:\s+bro|\s+please)?|yeah|yep|yup|sure|ok(?:ay)?|of\s+course|let'?s\s+go|haudu|howdu|haan|ji|definitely|absolutely)[!.,\s]*$",
    re.IGNORECASE,
)
_NEGATIVE_RE = re.compile(
    r"^(?:no(?:\s+bro|\s+thanks?)?|nope|nah|not\s+now|maybe\s+later|illa|illaa|never\s+mind|skip)[!.,\s]*$",
    re.IGNORECASE,
)
_SHOW_NOW_RE = re.compile(r"\b(?:show|find|search|recommend|anything|any|skip)\b", re.IGNORECASE)


_RESTAURANT_JOKES = (
    "Haha! 😄 Why did the tomato blush at the restaurant? Because it saw the salad dressing! Want another joke, or should I help you find a fun place to hang out with friends?",
    "What do you call a fake noodle? An impasta! 🍝 Want to hear another one, or are we finding a restaurant today?",
    "Why don't eggs tell jokes at brunch? They'd crack each other up! 🍳 Want one more, or shall we explore some dining spots?",
)


def _get_memory_store(request: Request):
    from app.services.conversation_memory import ConversationMemoryStore

    store = getattr(request.app.state, "conversation_memory", None)
    if store is None:
        store = ConversationMemoryStore(max_sessions=512, ttl_seconds=3600.0)
        request.app.state.conversation_memory = store
    return store


def _answer_followup_from_memory(msg: str, last_recs: List[Dict[str, Any]], turn_type: str) -> tuple[str, List[Dict[str, Any]]]:
    """Answer details/comparison follow-up strictly from verified last_recommendations."""
    low = msg.lower()
    if not last_recs:
        return "I don't have previous recommendations in this conversation yet. Ask me to find restaurants first!", []

    if turn_type == "details":
        idx = 0
        if any(w in low for w in ("second", "2nd")):
            idx = 1
        elif any(w in low for w in ("third", "3rd")):
            idx = 2
        elif "last" in low:
            idx = len(last_recs) - 1
        else:
            for i, rec in enumerate(last_recs):
                name = str(rec.get("restaurant_name") or "").lower()
                if name and name in low:
                    idx = i
                    break
        if idx >= len(last_recs):
            idx = len(last_recs) - 1
        rec = last_recs[idx]
        name = rec.get("restaurant_name") or "Restaurant"
        rating = f"{rec['rating']}/5" if rec.get("rating") is not None else "Not rated"
        cost = f"₹{rec['cost']} for two" if rec.get("cost") is not None else "Price unavailable"
        cuisine = rec.get("cuisine") or "Cuisine not listed"
        address = rec.get("address") or rec.get("location") or "Address unavailable"
        pos = rec.get("positive_evidence") or rec.get("explanation") or "Verified customer reviews available."
        neg = rec.get("negative_evidence")
        maps = rec.get("google_maps_url")
        lines = [
            f"Here are the verified details for {name}:",
            f"• Rating: {rating} | Cost: {cost}",
            f"• Cuisine: {cuisine}",
            f"• Address: {address}",
            f"• Review highlight: {pos}",
        ]
        if neg:
            lines.append(f"• Caution note: {neg}")
        if maps:
            lines.append(f"• Google Maps: {maps}")
        return "\n".join(lines), [rec]

    # comparison
    if any(w in low for w in ("cheapest", "affordable", "lowest", "budget")):
        priced = [r for r in last_recs if r.get("cost") is not None]
        if not priced:
            return "Cost details weren't available for those restaurants.", last_recs
        cheapest = min(priced, key=lambda r: int(r["cost"]))
        return (
            f"The most affordable option is {cheapest['restaurant_name']} at ₹{cheapest['cost']} for two "
            f"(Rating: {cheapest.get('rating', 'N/A')}/5, {cheapest.get('address') or cheapest.get('location') or ''})."
        ).strip(), [cheapest]

    if any(w in low for w in ("best", "highest", "top rated", "rating")):
        rated = [r for r in last_recs if r.get("rating") is not None]
        if not rated:
            return "Ratings weren't available for those restaurants.", last_recs
        best = max(rated, key=lambda r: float(r["rating"]))
        return (
            f"The highest-rated option is {best['restaurant_name']} with {best['rating']}/5 "
            f"(₹{best.get('cost', 'N/A')} for two, {best.get('address') or best.get('location') or ''})."
        ).strip(), [best]

    lines = ["Here's a quick comparison of your current matches:"]
    for i, r in enumerate(last_recs, start=1):
        lines.append(
            f"{i}. {r.get('restaurant_name')} — ⭐ {r.get('rating', 'N/A')}/5 | "
            f"₹{r.get('cost', 'N/A')} for two | {r.get('cuisine') or 'Various'}"
        )
    return "\n".join(lines), last_recs


@router.post("/chat", response_model=ChatResponse)
async def chat_with_vibefinder(
    payload: ChatRequest,
    request: Request,
) -> ChatResponse:
    """Answer restaurant, occasion, review, or usage questions by reusing existing services."""
    lang = normalize_language(payload.language)
    msg = payload.message.strip()
    low = msg.lower()
    memory_store = _get_memory_store(request)
    session = memory_store.get_or_create(payload.conversation_id or payload.session_id)
    cid = session.conversation_id
    memory_store.append_turn(session, "user", msg)

    def _reply(
        *,
        reply: str,
        status: str = "ok",
        recommendations: Optional[List[Dict[str, Any]]] = None,
        turn_type: Optional[str] = None,
    ) -> ChatResponse:
        memory_store.append_turn(session, "assistant", reply, intent=status, turn_type=turn_type)
        return ChatResponse(
            status=status,
            language=lang,
            conversation_id=cid,
            session_id=cid,
            reply=reply,
            recommendations=recommendations or [],
        )

    greeting_reply = _detect_greeting_reply(msg)
    if greeting_reply is not None or is_multilingual_greeting(msg):
        session.pending_followup = None
        reply_txt = greeting_reply if (lang == "en" and greeting_reply) else msg_t(lang, "greeting")
        return _reply(status="greeting", reply=reply_txt, turn_type="greeting")

    if low == "help" or any(k in low for k in _HELP_KEYWORDS):
        session.pending_followup = None
        return _reply(
            status="help",
            turn_type="help",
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

    pending = session.pending_followup
    is_affirmative = bool(_AFFIRMATIVE_RE.match(msg))
    is_negative = bool(_NEGATIVE_RE.match(msg))

    if is_negative:
        session.pending_followup = None
        return _reply(
            status="clarify",
            turn_type="casual",
            reply="No problem at all! 😊 Let me know anytime if you'd like help finding a restaurant, cafe, or dining spot.",
        )

    if pending == "more_jokes" and is_affirmative:
        joke = _RESTAURANT_JOKES[session.joke_index % len(_RESTAURANT_JOKES)]
        session.joke_index += 1
        session.pending_followup = "more_jokes"
        memory_store.save(session)
        return _reply(status="out_of_domain", reply=joke, turn_type="casual")

    if pending == "confirm_discovery" and is_affirmative:
        session.pending_followup = "ask_location"
        memory_store.save(session)
        return _reply(
            status="clarify",
            turn_type="followup",
            reply="Great! 😊 Which area or city are you looking for a restaurant in?",
        )

    if is_affirmative and not pending:
        session.pending_followup = "ask_location"
        memory_store.save(session)
        return _reply(
            status="clarify",
            turn_type="followup",
            reply="Great! 😊 Which area or city are you looking for a restaurant in?",
        )

    run_query = msg
    effective_occasion = payload.occasion
    effective_filters = payload.filters

    if pending == "ask_location":
        loc = extract_location_intent(msg)
        if not loc and len(msg.split()) <= 3 and not _is_out_of_domain_query(msg):
            loc = re.sub(r"^(?:in|at|near|around)\s+", "", msg, flags=re.IGNORECASE).strip(" .?!")
        if not loc and re.match(r"^(?:in|at|near)\s+[A-Za-z]", msg, re.IGNORECASE):
            loc = re.sub(r"^(?:in|at|near)\s+", "", msg, flags=re.IGNORECASE).strip(" .?!")
        if loc:
            session.active_filters["location"] = loc
            cost_m = re.search(r"(?:under|below|within|max|budget)?\s*(?:₹|rs\.?|inr)?\s*(\d{3,5})", low)
            if cost_m and any(w in low for w in ("under", "below", "budget", "₹", "rs", "inr")):
                session.active_filters["max_cost"] = int(cost_m.group(1))
                session.pending_followup = None
                run_query = f"restaurant in {loc} under {session.active_filters['max_cost']}"
            else:
                session.pending_followup = "ask_budget_or_cuisine"
                memory_store.save(session)
                return _reply(
                    status="clarify",
                    turn_type="followup",
                    reply=f"Got it — looking in {loc}! 😊 Any preferred budget or cuisine (e.g., under ₹1000 or North Indian)?",
                )

    elif pending == "ask_budget_or_cuisine":
        cost_m = re.search(r"(?:₹|rs\.?|inr|under|below|within|max|budget)\s*(\d{3,5})", low) or re.fullmatch(r"\s*(\d{3,5})\s*", low)
        if cost_m:
            session.active_filters["max_cost"] = int(cost_m.group(1))
        loc_override = extract_location_intent(msg)
        if loc_override:
            session.active_filters["location"] = loc_override
        session.pending_followup = None
        parts = ["restaurant"]
        if session.active_filters.get("occasion"):
            parts.append(f"for {session.active_filters['occasion']}")
        if session.active_filters.get("location"):
            parts.append(f"in {session.active_filters['location']}")
        if session.active_filters.get("max_cost"):
            parts.append(f"under {session.active_filters['max_cost']}")
        if not _SHOW_NOW_RE.search(low) and not cost_m and not loc_override:
            parts.append(msg)
        run_query = " ".join(parts)
        effective_occasion = effective_occasion or session.active_filters.get("occasion")
        effective_filters = RetrievalFilters(
            location=session.active_filters.get("location"),
            cuisine=session.active_filters.get("cuisine"),
            max_cost=session.active_filters.get("max_cost"),
        )

    else:
        from app.agents.coordinator import CoordinatorAgent

        conv_ctx_pre = memory_store.to_coordinator_context(session)
        pre_probe = CoordinatorAgent().create_plan(
            query=run_query,
            occasion=effective_occasion,
            filters=effective_filters,
            language=lang,
            conversation_context=conv_ctx_pre,
        )
        if pre_probe.turn_type not in ("followup", "filter_modification", "details", "comparison") and _is_out_of_domain_query(msg):
            if "joke" in low:
                joke = _RESTAURANT_JOKES[session.joke_index % len(_RESTAURANT_JOKES)]
                session.joke_index += 1
                session.pending_followup = "more_jokes"
                memory_store.save(session)
                return _reply(status="out_of_domain", reply=joke, turn_type="casual")
            ood_reply = build_out_of_domain_reply(msg, lang)
            if ood_reply.strip().endswith("?"):
                session.pending_followup = "confirm_discovery"
                if "hang out with friends" in ood_reply.lower():
                    session.active_filters["occasion"] = "Friends' meetup"
                elif "movie night" in ood_reply.lower():
                    session.active_filters["occasion"] = "Date night"
            else:
                session.pending_followup = None
            memory_store.save(session)
            return _reply(status="out_of_domain", reply=ood_reply, turn_type="unrelated")

    # Let CoordinatorAgent classify new_search vs followup vs filter_modification vs details vs comparison
    from app.agents.coordinator import CoordinatorAgent
    from app.models.agentic import AgenticRecommendRequest
    from app.services.agent_orchestrator import AgentOrchestrator

    conv_ctx = memory_store.to_coordinator_context(session)
    coord_probe = CoordinatorAgent().create_plan(
        query=run_query,
        occasion=effective_occasion,
        filters=effective_filters,
        language=lang,
        conversation_context=conv_ctx,
    )
    if coord_probe.turn_type in ("details", "comparison"):
        from app.agents.decision_agent import DecisionAndRankingAgent

        ans_text, ans_recs = DecisionAndRankingAgent().compare_previous_results(
            query=msg,
            last_recs=session.last_recommendations,
            active_filters=session.active_filters,
            turn_type=coord_probe.turn_type,
        )
        ans_status = "ok" if ans_recs else "clarify"
        return _reply(status=ans_status, reply=ans_text, recommendations=ans_recs, turn_type=coord_probe.turn_type)

    if coord_probe.turn_type == "new_search":
        # Genuinely new search: do not carry over stale filters from an unrelated previous search
        memory_store.reset_search_context(session)
        conv_ctx = memory_store.to_coordinator_context(session)

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    retriever = _get_retriever(request, settings)

    db_path = Path(getattr(request.app.state, "sqlite_db_path", "data/processed/vibefinder.db"))
    orch = getattr(request.app.state, "agent_orchestrator", None) or AgentOrchestrator(
        retriever=retriever,
        settings=settings,
        sqlite_db_path=db_path,
    )
    agentic_resp = orch.run(
        AgenticRecommendRequest(
            query=run_query,
            occasion=effective_occasion,
            filters=effective_filters,
            top_k=3,
            language=lang,
            conversation_id=cid,
            conversation_context=conv_ctx,
        )
    )

    if agentic_resp.status == "out_of_domain":
        return _reply(
            status="out_of_domain",
            reply=agentic_resp.message or msg_t(lang, "out_of_domain"),
            turn_type="unrelated",
        )

    if agentic_resp.status == "error":
        return _reply(
            status="error",
            reply="The restaurant search index is temporarily unavailable. Please try again shortly.",
            turn_type="error",
        )

    if agentic_resp.status == "no_matches" or not agentic_resp.restaurants:
        return _reply(
            status="insufficient_evidence",
            reply=agentic_resp.message or msg_t(lang, "no_matches"),
            turn_type=coord_probe.turn_type,
        )

    agent_recs: List[Dict[str, Any]] = []
    coord_meta = (agentic_resp.agent_summary or {}).get("coordinator", {})
    is_cmp = bool(coord_meta.get("is_comparison_query"))
    intro = msg_t(lang, "chat_cmp_intro") if is_cmp else msg_t(lang, "chat_intro")
    lines = [intro]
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
                "positive_findings": r.positive_findings,
                "negative_findings": r.negative_findings,
                "aspect_assessments": r.aspect_assessments,
                "food_score": r.food_score,
                "ambience_score": r.ambience_score,
                "service_score": r.service_score,
                "value_score": r.value_score,
                "overall_score": r.overall_score,
                "confidence": r.confidence,
                "occasion": r.occasion,
                "occasion_evidence_level": r.occasion_evidence_level,
                "occasion_evidence": r.occasion_evidence,
                "explanation": r.explanation,
                "google_maps_url": r.google_maps_url,
            }
        )

    # Persist updated search context & recommendations in per-session memory
    session.active_intent = "restaurant_search"
    session.active_query = coord_meta.get("retrieval_query") or run_query
    session.active_filters = {
        "location": coord_meta.get("location"),
        "cuisine": coord_meta.get("cuisine"),
        "max_cost": coord_meta.get("max_cost"),
        "min_rating": coord_meta.get("min_rating"),
        "occasion": coord_meta.get("occasion"),
        "mood": coord_meta.get("mood"),
        "requested_aspects": list(coord_meta.get("requested_aspects") or []),
        "review_intent": coord_meta.get("review_intent"),
    }
    session.last_recommendations = agent_recs
    for rec in agent_recs:
        rid = rec.get("restaurant_id")
        if rid and rid not in session.shown_restaurant_ids:
            session.shown_restaurant_ids.append(rid)
    memory_store.save(session)

    return _reply(
        status="ok",
        reply="\n".join(lines),
        recommendations=agent_recs,
        turn_type=coord_meta.get("turn_type") or coord_probe.turn_type,
    )


class RestaurantDetailResponse(BaseModel):
    """Verified restaurant details for shareable restaurant links."""

    restaurant_id: str
    restaurant_name: str
    rating: Optional[float] = None
    cost: Optional[int] = None
    cuisine: Optional[str] = None
    location: Optional[str] = None
    address: Optional[str] = None
    listed_in_city: Optional[str] = None
    rest_type: Optional[str] = None
    dish_liked: Optional[str] = None
    review_count: Optional[int] = None
    positive_evidence: Optional[str] = None
    negative_evidence: Optional[str] = None
    neutral_evidence: Optional[str] = None
    google_maps_url: Optional[str] = None


_VALID_RESTAURANT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


@router.get("/restaurants/{restaurant_id}", response_model=RestaurantDetailResponse)
async def get_restaurant_details(restaurant_id: str, request: Request) -> RestaurantDetailResponse:
    """Return verified SQLite + review evidence details for a shareable restaurant link."""
    clean_id = (restaurant_id or "").strip()
    if not _VALID_RESTAURANT_ID_RE.match(clean_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Restaurant not found or unavailable.")

    db_path = Path(getattr(request.app.state, "sqlite_db_path", "data/processed/vibefinder.db"))
    if not db_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Restaurant database unavailable.")

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        try:
            row = conn.execute(
                "SELECT restaurant_id, name, address, location, listed_in_city, cuisines, "
                "approx_cost_num, rate_num, rest_type, dish_liked, review_count "
                "FROM restaurants WHERE restaurant_id = ?",
                (clean_id,),
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("SQLite detail lookup failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Unable to load restaurant details.") from exc

    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Restaurant not found or unavailable.")

    from app.agents.decision_agent import build_verified_maps_url
    from app.services.guardrails import fix_mojibake, sanitize_user_facing_text
    from app.services.sentiment_intelligence import analyze_review_sentiment, safe_preserve_review_snippet

    name = fix_mojibake(row[1]) or str(row[1])
    address = fix_mojibake(row[2])
    location = fix_mojibake(row[3])
    listed_in_city = fix_mojibake(row[4])
    cuisine = fix_mojibake(row[5])
    cost = int(row[6]) if row[6] is not None else None
    rating = float(row[7]) if row[7] is not None else None
    rest_type = fix_mojibake(row[8])
    dish_liked = fix_mojibake(row[9])
    review_count = int(row[10]) if row[10] is not None else None

    pos_ev: Optional[str] = None
    neg_ev: Optional[str] = None
    neu_ev: Optional[str] = None

    try:
        settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
        retriever = _get_retriever(request, settings)
        col = retriever._get_collection()
        raw_docs = col.get(
            where={"$and": [{"restaurant_id": {"$eq": clean_id}}, {"chunk_type": {"$eq": "review_evidence"}}]},
            limit=4,
            include=["documents"],
        )
        for doc in raw_docs.get("documents") or []:
            cleaned = sanitize_user_facing_text(str(doc).replace("Customer Reviews:\n", "").strip())
            if not cleaned:
                continue
            sent = analyze_review_sentiment(cleaned, rating_hint=rating)
            if sent.overall == "Positive" and not pos_ev:
                pos_ev = safe_preserve_review_snippet(cleaned, 320)
            elif sent.overall == "Negative" and not neg_ev:
                neg_ev = safe_preserve_review_snippet(cleaned, 320)
            elif sent.overall == "Mixed":
                if not pos_ev and sent.positive_clauses:
                    pos_ev = safe_preserve_review_snippet(" ".join(sent.positive_clauses), 320)
                if not neg_ev and (sent.hygiene_warning_clauses or sent.negative_clauses):
                    neg_ev = safe_preserve_review_snippet(" ".join(sent.hygiene_warning_clauses or sent.negative_clauses), 320)
            elif sent.overall == "Neutral" and not neu_ev:
                neu_ev = safe_preserve_review_snippet(cleaned, 320)
    except Exception:
        # Non-blocking: SQLite details still render cleanly if ChromaDB has no chunks
        pass

    return RestaurantDetailResponse(
        restaurant_id=str(row[0]),
        restaurant_name=name,
        rating=rating,
        cost=cost,
        cuisine=cuisine,
        location=location,
        address=address,
        listed_in_city=listed_in_city,
        rest_type=rest_type,
        dish_liked=dish_liked,
        review_count=review_count,
        positive_evidence=pos_ev,
        negative_evidence=neg_ev,
        neutral_evidence=neu_ev,
        google_maps_url=build_verified_maps_url(name, address, location),
    )
