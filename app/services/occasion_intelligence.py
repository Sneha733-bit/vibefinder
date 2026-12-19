"""Shared occasion intent detection and occasion-specific review evidence evaluation."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from app.models.recommendation import VALID_OCCASIONS


class OccasionEvidenceAssessment(BaseModel):
    """Structured assessment of occasion suitability from a restaurant's own reviews."""

    occasion: Optional[str] = None
    evidence_level: str = Field(default="none")  # "explicit" | "indirect" | "none"
    suitability_status: str = Field(default="unknown")  # "confirmed" | "indirect" | "caution" | "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    supporting_snippets: List[str] = Field(default_factory=list)
    conflict_detected: bool = False
    explanation: str = ""


_OCCASION_INTENT_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Birthday", ("birthday", "bday", "b-day")),
    ("Anniversary", ("anniversary",)),
    ("Date night", ("date night", "candlelight", "candlelit", "romantic dinner", "romantic", "valentine", "date")),
    ("Family outing", ("family outing", "family dinner", "family lunch", "family gathering", "family")),
    ("Friends' meetup", ("friends' meetup", "friends meetup", "friends gathering", "hangout", "friends", "meetup")),
    ("Business meeting", ("business meeting", "corporate", "client dinner", "team lunch", "office meeting")),
    ("Vacation / Trip", ("vacation", "trip")),
    ("Casual dining", ("casual dining",)),
)

# Explicit vs indirect celebration/occasion cues (food-only praise is intentionally excluded!)
_OCCASION_EVIDENCE_CUES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = {
    # occasion_lower -> (explicit_terms, indirect_terms, conflict_terms)
    "birthday": (
        ("birthday", "bday", "b-day", "birthday party", "birthday celebration", "birthday dinner"),
        (
            "celebration",
            "celebrate",
            "party",
            "cake",
            "decorations",
            "group dining",
            "big group",
            "large group",
            "friends",
            "family",
            "festive",
            "spacious",
            "private dining",
            "live music",
            "dj",
            "lively",
        ),
        (),
    ),
    "anniversary": (
        ("anniversary",),
        (
            "romantic",
            "candlelight",
            "candlelit",
            "intimate",
            "cozy",
            "quiet",
            "warm lighting",
            "dim lighting",
            "couples",
            "special dinner",
            "celebration",
            "celebrate",
            "peaceful",
            "ambience",
        ),
        ("noisy", "loud", "crowded", "chaotic"),
    ),
    "date night": (
        ("date night", "date", "romantic", "candlelight", "candlelit", "couples"),
        ("intimate", "cozy", "quiet", "warm lighting", "dim lighting", "peaceful", "rooftop", "ambience"),
        ("noisy", "loud", "crowded", "chaotic"),
    ),
    "family outing": (
        ("family", "kids", "children", "family dinner", "family lunch"),
        ("spacious", "comfortable seating", "calm", "peaceful", "welcoming", "group", "all ages"),
        ("loud music", "bar only", "club"),
    ),
    "friends' meetup": (
        ("friends", "meetup", "hangout", "gang"),
        ("lively", "group", "music", "rooftop", "casual", "fun", "vibe", "party", "spacious"),
        (),
    ),
    "business meeting": (
        ("business", "corporate", "meeting", "client", "office"),
        ("quiet", "calm", "peaceful", "attentive service", "comfortable seating", "wifi"),
        ("noisy", "loud", "crowded", "dj"),
    ),
    "vacation / trip": (
        ("trip", "vacation", "tourist", "travel"),
        ("memorable", "popular", "local", "ambience", "experience", "rooftop"),
        (),
    ),
    "casual dining": (
        ("casual",),
        ("comfortable", "relaxed", "everyday", "cozy", "friendly"),
        (),
    ),
}


def detect_occasion_intent(
    query: str,
    explicit_occasion: Optional[str] = None,
    translated_query: Optional[str] = None,
) -> Optional[str]:
    """Detect or preserve an explicitly requested occasion without ever returning 'unknown'."""
    if explicit_occasion and str(explicit_occasion).strip():
        cleaned = str(explicit_occasion).strip()
        if cleaned.lower() != "unknown":
            return cleaned

    combined = f"{query or ''} {translated_query or ''}".lower()
    if not combined.strip():
        return None

    for occ in VALID_OCCASIONS:
        if occ.lower() in combined:
            return occ

    for canonical, keywords in _OCCASION_INTENT_PATTERNS:
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", combined):
                return canonical
    return None


def _match_terms(text_low: str, terms: Sequence[str]) -> List[str]:
    hits: List[str] = []
    for term in terms:
        if re.search(rf"\b{re.escape(term)}\b", text_low):
            hits.append(term)
    return hits


def evaluate_occasion_evidence(
    occasion: Optional[str],
    review_texts: Sequence[str],
) -> OccasionEvidenceAssessment:
    """Evaluate occasion suitability strictly from a restaurant's own review texts.

    General food praise (e.g., 'Food is awesome, loved it.') is NOT treated as
    birthday/anniversary/occasion suitability evidence.
    """
    clean_occ = (occasion or "").strip() or None
    if not clean_occ:
        return OccasionEvidenceAssessment(
            occasion=None,
            evidence_level="none",
            suitability_status="unknown",
            confidence=0.0,
            explanation="No specific occasion requested.",
        )

    cleaned_reviews = [str(t).strip() for t in review_texts if str(t or "").strip()]
    if not cleaned_reviews:
        return OccasionEvidenceAssessment(
            occasion=clean_occ,
            evidence_level="none",
            suitability_status="unknown",
            confidence=0.0,
            explanation=f"No customer review evidence available to verify {clean_occ} suitability.",
        )

    occ_low = clean_occ.lower()
    explicit_terms, indirect_terms, conflict_terms = _OCCASION_EVIDENCE_CUES.get(
        occ_low,
        ((occ_low,), ("celebration", "group", "ambience", "service"), ()),
    )

    explicit_snippets: List[str] = []
    indirect_snippets: List[str] = []
    conflict_hits: List[str] = []

    for rev in cleaned_reviews:
        low = rev.lower()
        exp_m = _match_terms(low, explicit_terms)
        ind_m = _match_terms(low, indirect_terms)
        conf_m = _match_terms(low, conflict_terms)
        if exp_m:
            explicit_snippets.append(rev[:220])
        elif ind_m:
            indirect_snippets.append(rev[:220])
        if conf_m:
            conflict_hits.extend(conf_m)

    if explicit_snippets:
        status = "caution" if conflict_hits else "confirmed"
        conf = 0.72 if conflict_hits else min(0.95, 0.82 + 0.05 * len(explicit_snippets))
        note = (
            f"Confirmed {clean_occ} evidence in customer reviews"
            + (f" (caution: reviews also mention {', '.join(sorted(set(conflict_hits)))})." if conflict_hits else ".")
        )
        return OccasionEvidenceAssessment(
            occasion=clean_occ,
            evidence_level="explicit",
            suitability_status=status,
            confidence=round(conf, 2),
            supporting_snippets=explicit_snippets[:3],
            conflict_detected=bool(conflict_hits),
            explanation=note,
        )

    if indirect_snippets:
        status = "caution" if conflict_hits else "indirect"
        conf = 0.45 if conflict_hits else min(0.75, 0.56 + 0.05 * len(indirect_snippets))
        note = (
            f"Indirect {clean_occ} suitability from celebration/ambience cues (not confirmed {clean_occ}-specific evidence)"
            + (f"; caution: {', '.join(sorted(set(conflict_hits)))}." if conflict_hits else ".")
        )
        return OccasionEvidenceAssessment(
            occasion=clean_occ,
            evidence_level="indirect",
            suitability_status=status,
            confidence=round(conf, 2),
            supporting_snippets=indirect_snippets[:3],
            conflict_detected=bool(conflict_hits),
            explanation=note,
        )

    return OccasionEvidenceAssessment(
        occasion=clean_occ,
        evidence_level="none",
        suitability_status="unknown",
        confidence=0.0,
        supporting_snippets=[],
        conflict_detected=bool(conflict_hits),
        explanation=f"Retrieved reviews lack {clean_occ}-specific or indirect celebration/ambience evidence.",
    )
