"""Agent 1: Coordinator Agent — parses intent, builds execution plan, and sets scoring weights."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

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
from app.services.occasion_intelligence import detect_occasion_intent
from app.services.location_intelligence import extract_location_intent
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

_NEGATIVE_REVIEW_INTENT_RE = re.compile(
    r"\b(?:negative|bad|poor|worst|terrible|horrible|rude|dirty|unclean|unhygienic|slow|overpriced)\s+(?:\w+\s+){0,2}(?:reviews?|ratings?|feedback|service|food|hygiene|ambience|staff)\b|\b(?:complaints?|criticisms?)\b",
    re.IGNORECASE,
)

_HYGIENE_QUERY_RE = re.compile(r"\b(?:hygiene|hygienic|clean|cleanliness|sanitary|neat|tidy)\b", re.IGNORECASE)
_SERVICE_QUERY_RE = re.compile(r"\b(?:service|staff|waiter|servers|hospitality|behaviour|behavior)\b", re.IGNORECASE)
_FOOD_QUERY_RE = re.compile(r"\b(?:food|taste|tasty|delicious|dish|dishes|quality|meal)\b", re.IGNORECASE)
_AMBIENCE_QUERY_RE = re.compile(r"\b(?:ambience|ambiance|atmosphere|decor|interior|quiet|noise|noisy|romantic)\b", re.IGNORECASE)
_VALUE_QUERY_RE = re.compile(r"\b(?:value|budget|price|cost|cheap|affordable|expensive|overpriced)\b", re.IGNORECASE)

_HOTEL_LODGING_ONLY_RE = re.compile(
    r"\b(?:hotel\s+rooms?|stay\s+overnight|lodging|accommodation|check[- ]?in|book\s+a\s+room|resort\s+stay)\b",
    re.IGNORECASE,
)


_FOLLOWUP_LIMIT_RE = re.compile(
    r"\b(?:top\s*(\d+)|recommend\s+top\s*(\d+)|show\s+(?:me\s+)?top\s*(\d+)|give\s+(?:me\s+)?another\s*(\d+)|another\s*(\d+)|show\s+(?:me\s+)?more|more\s+options|more\s+restaurants|any\s+better\s+options|better\s+options|next\s+(\d+))\b",
    re.IGNORECASE,
)
_REMOVE_BUDGET_RE = re.compile(
    r"\b(?:remove|clear|no|without|any|drop)\s+(?:the\s+)?(?:budget|price|cost)\s*(?:restriction|limit|filter|cap)?\b",
    re.IGNORECASE,
)
_HIGH_RATING_RE = re.compile(
    r"\b(?:only\s+)?(?:highly\s+rated|high\s+rated|top\s+rated|best\s+rated|good\s+rating|4\+\s*rated)\b",
    re.IGNORECASE,
)
_NEARBY_RE = re.compile(r"\b(?:nearby|near\s+me|close\s+by|around\s+here)\b", re.IGNORECASE)
_DETAILS_FOLLOWUP_RE = re.compile(
    r"\b(?:tell\s+me\s+more\s+about|more\s+about|details?\s+(?:about|of|for)|about\s+the\s+(?:first|second|third|1st|2nd|3rd|last)|why\s+did\s+you\s+recommend|what\s+are\s+the\s+disadvantages|disadvantages?\s+(?:of|for)|cons\s+of|is\s+(?:the\s+)?(?:first|second|third|1st|2nd|3rd|this|that)(?:\s+one)?\s+suitable\s+for)\b",
    re.IGNORECASE,
)
_RESULT_COMPARISON_RE = re.compile(
    r"\b(?:which\s+(?:(?:one|restaurant)\s+)?(?:is|are)\s+(?:cheapest|best|highest|better|most\s+affordable|lowest|best\s+rated)|which\s+(?:(?:one|restaurant)\s+)?has\s+(?:the\s+)?(?:best|better|highest|lowest)\s+(?:ambience|ambiance|food|service|value|rating|price)|which\s+(?:one|restaurant)\s+should\s+i\s+choose|cheapest\s+one|best\s+rated\s+one|compare\s+(?:them|these|those|all(?:\s+three|\s+3)?|the\s+(?:three|3|two|2|options)|other\s+two)|is\s+the\s+(?:first|second|third|1st|2nd|3rd)(?:\s+one)?\s+better\s+than|give\s+(?:me\s+)?the\s+ranking(?:\s+again)?|show\s+(?:me\s+)?the\s+ranking|out\s+of\s+(?:the\s+)?(?:3|three|2|two))\b",
    re.IGNORECASE,
)
_ASPECT_FOLLOWUP_RE = re.compile(
    r"^(?:what|how)\s+about\s+(?:the\s+)?(ambience|ambiance|food|service|hygiene|cleanliness|value|price)\b[?!.\s]*$",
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
        conversation_context: Optional[Dict[str, Any]] = None,
    ) -> CoordinatorPlan:
        lang = normalize_language(language)
        clean_query = (query or "").strip()
        low = clean_query.lower()

        ctx = conversation_context or {}
        active_query: Optional[str] = ctx.get("active_query")
        active_filters: Dict[str, Any] = dict(ctx.get("active_filters") or {})
        last_recs: List[Dict[str, Any]] = list(ctx.get("last_recommendations") or [])
        shown_ids: List[str] = list(ctx.get("shown_restaurant_ids") or [])

        # Handle conversational details / comparison on previous recommendations
        if _DETAILS_FOLLOWUP_RE.search(low):
            return CoordinatorPlan(
                user_query=clean_query,
                retrieval_query=active_query or clean_query,
                language=lang,
                turn_type="details",
                location=active_filters.get("location"),
                occasion=active_filters.get("occasion"),
                cuisine=active_filters.get("cuisine"),
                max_cost=active_filters.get("max_cost"),
                min_rating=active_filters.get("min_rating"),
                requested_aspects=list(active_filters.get("requested_aspects") or []),
                review_intent=active_filters.get("review_intent"),
            )

        if _RESULT_COMPARISON_RE.search(low):
            return CoordinatorPlan(
                user_query=clean_query,
                retrieval_query=active_query or clean_query,
                language=lang,
                turn_type="comparison",
                is_comparison_query=True,
                location=active_filters.get("location"),
                occasion=active_filters.get("occasion"),
                cuisine=active_filters.get("cuisine"),
                max_cost=active_filters.get("max_cost"),
                min_rating=active_filters.get("min_rating"),
                requested_aspects=list(active_filters.get("requested_aspects") or []),
                review_intent=active_filters.get("review_intent"),
            )

        # Detect contextual follow-up or filter modification against active search
        limit_match = _FOLLOWUP_LIMIT_RE.search(low)
        aspect_followup_match = _ASPECT_FOLLOWUP_RE.match(low)
        is_remove_budget = bool(_REMOVE_BUDGET_RE.search(low))
        is_high_rating = bool(_HIGH_RATING_RE.search(low))
        is_nearby = bool(_NEARBY_RE.search(low))
        budget_only_m = re.match(
            r"^(?:show\s+(?:restaurants\s+)?|find\s+(?:restaurants\s+)?)?(?:within|under|below|max|budget)\s*(?:₹|rs\.?|inr)?\s*(\d{3,5})[?!.\s]*$",
            low,
        )
        is_short_filter_mod = bool(
            active_query
            and (
                limit_match
                or aspect_followup_match
                or is_remove_budget
                or is_high_rating
                or is_nearby
                or budget_only_m
            )
        )

        has_structured_filters = bool(
            is_short_filter_mod
            or (occasion and occasion.strip())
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
                turn_type="greeting",
                greeting_reply=msg_t(lang, "greeting"),
            )

        has_dining_intent = (
            is_short_filter_mod
            or any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in _DINING_KEYWORDS)
            or contains_multilingual_dining_intent(clean_query)
            or extract_location_intent(clean_query) is not None
            or detect_occasion_intent(clean_query) is not None
            or bool(re.search(r"\b(?:under|below|within|max|budget)\s*(?:₹|rs\.?|inr)?\s*\d{3,5}\b", low))
        )
        if not has_structured_filters and clean_query and not has_dining_intent:
            return CoordinatorPlan(
                user_query=clean_query,
                language=lang,
                is_out_of_domain=True,
                turn_type="unrelated",
            )

        if is_short_filter_mod and active_query:
            base_query = active_query
            retrieval_query = translate_query_to_english_for_retrieval(base_query, lang, settings=settings)
            r_low = retrieval_query.lower()

            detected_occasion = active_filters.get("occasion") or (occasion.strip() if occasion and occasion.strip() else None)
            detected_cuisine = active_filters.get("cuisine") or (filters.cuisine if filters else None)
            detected_location = extract_location_intent(clean_query, None, retrieval_query) or active_filters.get("location") or (filters.location.strip() if filters and filters.location else None)

            if is_remove_budget:
                detected_max_cost = None
            elif budget_only_m:
                detected_max_cost = int(budget_only_m.group(1))
            else:
                detected_max_cost = active_filters.get("max_cost")
                if detected_max_cost is None and filters and filters.max_cost is not None:
                    detected_max_cost = filters.max_cost

            detected_min_rating = 4.0 if is_high_rating else active_filters.get("min_rating")
            if detected_min_rating is None and filters and filters.min_rating is not None:
                detected_min_rating = filters.min_rating

            req_aspects = list(active_filters.get("requested_aspects") or [])
            if aspect_followup_match:
                asp = aspect_followup_match.group(1).lower()
                asp_norm = "ambience" if asp == "ambiance" else ("hygiene" if asp == "cleanliness" else ("value" if asp == "price" else asp))
                if asp_norm not in req_aspects:
                    req_aspects.append(asp_norm)

            top_k_override: Optional[int] = None
            exclude_ids: List[str] = []
            if limit_match:
                for grp in limit_match.groups():
                    if grp and grp.isdigit():
                        top_k_override = max(1, min(5, int(grp)))
                        break
                if any(w in low for w in ("more", "another", "better", "next")):
                    exclude_ids = list(shown_ids)

            weights = dict(DEFAULT_SCORING_WEIGHTS)
            if "ambience" in req_aspects:
                weights["ambience"] += 0.14
            if "hygiene" in req_aspects:
                weights["service"] += 0.08
                weights["ambience"] += 0.08
            if is_high_rating:
                weights["food"] += 0.10
                weights["relevance"] += 0.08

            turn_kind = (
                "filter_modification"
                if (is_remove_budget or budget_only_m or is_high_rating or aspect_followup_match or is_nearby)
                else "followup"
            )
            return CoordinatorPlan(
                user_query=clean_query,
                retrieval_query=retrieval_query,
                language=lang,
                mood=active_filters.get("mood"),
                occasion=detected_occasion,
                cuisine=detected_cuisine,
                location=detected_location,
                max_cost=detected_max_cost,
                min_rating=detected_min_rating,
                preferred_experience=detected_occasion or retrieval_query,
                relevant_aspects=["food", "ambience", "service", "cleanliness", "value"],
                requested_aspects=req_aspects,
                scoring_weights=_normalize_weights(weights),
                review_intent=active_filters.get("review_intent"),
                turn_type=turn_kind,
                top_k_override=top_k_override,
                exclude_restaurant_ids=exclude_ids,
                clear_budget=is_remove_budget,
            )

        retrieval_query = translate_query_to_english_for_retrieval(clean_query, lang, settings=settings)
        r_low = retrieval_query.lower()

        query_occasion = detect_occasion_intent(clean_query, None, retrieval_query)
        detected_occasion = query_occasion or (occasion.strip() if occasion and occasion.strip() else None)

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

        query_location = extract_location_intent(clean_query, None, retrieval_query)
        detected_location = query_location or (filters.location.strip() if filters and filters.location else None)

        is_lodging_only = bool(_HOTEL_LODGING_ONLY_RE.search(low))
        is_hotel_query = bool(re.search(r"\bhotels?\b", low))
        review_intent = "negative" if _NEGATIVE_REVIEW_INTENT_RE.search(r_low) or _NEGATIVE_REVIEW_INTENT_RE.search(low) else None

        requested_aspects: List[str] = []
        if _HYGIENE_QUERY_RE.search(r_low) or _HYGIENE_QUERY_RE.search(low):
            requested_aspects.append("hygiene")
        if _SERVICE_QUERY_RE.search(r_low) or _SERVICE_QUERY_RE.search(low):
            requested_aspects.append("service")
        if _FOOD_QUERY_RE.search(r_low) or _FOOD_QUERY_RE.search(low):
            requested_aspects.append("food")
        if _AMBIENCE_QUERY_RE.search(r_low) or _AMBIENCE_QUERY_RE.search(low):
            requested_aspects.append("ambience")
        if _VALUE_QUERY_RE.search(r_low) or _VALUE_QUERY_RE.search(low):
            requested_aspects.append("value")

        return CoordinatorPlan(
            user_query=clean_query,
            retrieval_query=retrieval_query,
            language=lang,
            mood=detected_mood,
            occasion=detected_occasion,
            cuisine=detected_cuisine,
            location=detected_location,
            max_cost=detected_max_cost,
            min_rating=filters.min_rating if filters else None,
            preferred_experience=detected_mood or detected_occasion or retrieval_query or clean_query or None,
            relevant_aspects=["food", "ambience", "service", "cleanliness", "value"],
            requested_aspects=requested_aspects,
            scoring_weights=_normalize_weights(weights),
            is_comparison_query=bool(_COMPARISON_RE.search(r_low) or _COMPARISON_RE.search(clean_query)),
            review_intent=review_intent,
            is_hotel_query=is_hotel_query,
            is_lodging_only=is_lodging_only,
        )
