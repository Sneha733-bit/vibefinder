"""Agent 1: Coordinator Agent — parses intent, builds execution plan, and sets scoring weights."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from app.config import Settings
from app.models.agentic import CoordinatorPlan
from app.models.recommendation import VALID_OCCASIONS
from app.services.i18n import (
    contains_multilingual_dining_intent,
    is_multilingual_greeting,
    msg_t,
    normalize_language,
    translate_query_to_english_for_retrieval,
)
from app.services.retrieval_service import RetrievalFilters

DEFAULT_SCORING_WEIGHTS: Dict[str, float] = {
    "food": 0.30,
    "ambience": 0.22,
    "service": 0.18,
    "value": 0.15,
    "relevance": 0.15,
}

_CUISINE_KEYWORDS = (
    "north indian", "south indian", "italian", "chinese", "andhra",
    "continental", "mexican", "thai", "mughlai", "biryani", "seafood",
    "pizza", "pasta", "cafe", "bakery", "desserts", "fast food",
)

_MOOD_PATTERNS = (
    ("cozy & peaceful", ("cozy", "cosy", "peaceful", "quiet", "calm", "relaxed")),
    ("romantic & elegant", ("romantic", "candlelight", "candlelit", "intimate", "elegant")),
    ("lively & energetic", ("lively", "energetic", "vibrant", "music", "party", "fun")),
    ("rooftop & open air", ("rooftop", "open air", "terrace", "outdoor", "garden")),
    ("luxury & fine dining", ("luxury", "fine dining", "upscale", "premium")),
)

_GREETING_RE = re.compile(
    r"^(?:hi+|hello+|hey+|hey\s+there|hi\s+bro|hi\s+there|hiya|yo|good\s+morning|good\s+afternoon|good\s+evening|how\s+are\s+(?:you|u)(?:\s+doing)?|what(?:'s|\s+is)\s+up)[!?. ,]*$",
    re.IGNORECASE,
)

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
    "places", "hangout", "service", "value", "indian", "italian", "chinese",
    "andhra", "continental", "mexican", "thai", "mughlai", "seafood", "vegan",
    "bangalore", "bengaluru", "koramangala", "indiranagar", "banashankari",
    "jayanagar", "whitefield", "hsr", "btm", "mg road",
)

_OUT_OF_DOMAIN_PATTERNS = (
    re.compile(r"\b(?:capital of|weather|forecast|president|prime minister|news|cricket|football|movie|song|lyrics)\b", re.IGNORECASE),
    re.compile(r"\b(?:python|javascript|java|html|css|sql|code|programming|algorithm|debug|compile)\b", re.IGNORECASE),
    re.compile(r"\b(?:equation|calculate|homework|essay|poem|story|translate|define|meaning of)\b", re.IGNORECASE),
    re.compile(r"\b(?:tell me a joke|who is|what is the|how to install|bitcoin|crypto|stock price)\b", re.IGNORECASE),
)

_COMPARISON_RE = re.compile(
    r"\b(?:compare|comparison|better|best|versus|vs|which one|food and ambience|value for money)\b",
    re.IGNORECASE,
)


def _normalize_weights(raw: Dict[str, float]) -> Dict[str, float]:
    positive = {k: max(0.0, float(v)) for k, v in raw.items()}
    total = sum(positive.values())
    if total <= 0:
        return dict(DEFAULT_SCORING_WEIGHTS)
    return {k: round(v / total, 4) for k, v in positive.items()}


class CoordinatorAgent:
    """Understands user requirements and creates a structured multi-agent execution plan."""

    name = "Coordinator Agent"

    def create_plan(
        self,
        query: str,
        occasion: Optional[str] = None,
        filters: Optional[RetrievalFilters] = None,
        priorities: Optional[Dict[str, float]] = None,
        language: Optional[str] = None,
        settings: Optional[Settings] = None,
    ) -> CoordinatorPlan:
        lang = normalize_language(language)
        clean_query = (query or "").strip()
        low = clean_query.lower()

        has_structured_filters = bool(
            (occasion and occasion.strip())
            or (
                filters is not None
                and (
                    filters.location
                    or filters.cuisine
                    or filters.max_cost is not None
                    or filters.min_rating is not None
                )
            )
        )

        if not has_structured_filters and clean_query and (_GREETING_RE.match(clean_query) or is_multilingual_greeting(clean_query)):
            return CoordinatorPlan(
                user_query=clean_query,
                language=lang,
                is_greeting=True,
                greeting_reply=msg_t(lang, "greeting"),
            )

        has_dining_intent = any(kw in low for kw in _DINING_KEYWORDS) or contains_multilingual_dining_intent(clean_query)
        if not has_structured_filters and clean_query and not has_dining_intent:
            is_ood = any(p.search(clean_query) for p in _OUT_OF_DOMAIN_PATTERNS) or bool(
                re.fullmatch(r"[\d\W_]+", clean_query)
            ) or (" " not in clean_query and len(clean_query) >= 4 and not re.search(r"[aeiouy]", low))
            if is_ood:
                return CoordinatorPlan(
                    user_query=clean_query,
                    language=lang,
                    is_out_of_domain=True,
                )

        retrieval_query = translate_query_to_english_for_retrieval(clean_query, lang, settings=settings)
        r_low = retrieval_query.lower()

        detected_occasion = occasion.strip() if occasion and occasion.strip() else None
        if not detected_occasion:
            for occ in VALID_OCCASIONS:
                if occ.lower() in low:
                    detected_occasion = occ
                    break
            if not detected_occasion:
                if "birthday" in low:
                    detected_occasion = "Birthday"
                elif "anniversary" in low:
                    detected_occasion = "Anniversary"
                elif "date" in low or "romantic" in low:
                    detected_occasion = "Date night"
                elif "family" in low:
                    detected_occasion = "Family outing"
                elif "friends" in low or "meetup" in low:
                    detected_occasion = "Friends' meetup"

        detected_mood: Optional[str] = None
        for mood_label, kws in _MOOD_PATTERNS:
            if any(kw in low for kw in kws):
                detected_mood = mood_label
                break

        detected_cuisine = filters.cuisine if filters and filters.cuisine else None
        if not detected_cuisine:
            for c in _CUISINE_KEYWORDS:
                if c in low:
                    detected_cuisine = c.title()
                    break

        detected_max_cost = filters.max_cost if filters and filters.max_cost is not None else None
        if detected_max_cost is None:
            m = re.search(r"(?:under|below|within|max|budget)\s*(?:₹|rs\.?|inr)?\s*(\d{3,5})", low)
            if m:
                detected_max_cost = int(m.group(1))

        weights = dict(DEFAULT_SCORING_WEIGHTS)
        if priorities:
            for key in weights:
                if key in priorities:
                    weights[key] = float(priorities[key])
        else:
            if any(k in r_low for k in ("taste", "food", "delicious", "dish", "cuisine", "menu")):
                weights["food"] += 0.12
            if any(k in r_low for k in ("ambience", "ambiance", "cozy", "romantic", "rooftop", "quiet", "interior", "beautiful")):
                weights["ambience"] += 0.12
            if any(k in r_low for k in ("service", "staff", "wait", "hospitality", "friendly")):
                weights["service"] += 0.12
            if any(k in r_low for k in ("value", "budget", "cheap", "affordable", "price", "cost", "worth")):
                weights["value"] += 0.12

        return CoordinatorPlan(
            user_query=clean_query,
            retrieval_query=retrieval_query,
            language=lang,
            mood=detected_mood,
            occasion=detected_occasion,
            cuisine=detected_cuisine,
            location=filters.location if filters else None,
            max_cost=detected_max_cost,
            min_rating=filters.min_rating if filters else None,
            preferred_experience=detected_mood or detected_occasion or retrieval_query or clean_query or None,
            relevant_aspects=["food", "ambience", "service", "cleanliness", "value"],
            scoring_weights=_normalize_weights(weights),
            is_comparison_query=bool(_COMPARISON_RE.search(r_low) or _COMPARISON_RE.search(clean_query)),
        )
