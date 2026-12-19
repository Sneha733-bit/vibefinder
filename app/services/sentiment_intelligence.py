"""Context-aware, aspect-based sentiment analysis (Positive, Negative, Neutral, Mixed).

Distinguishes genuine complaints from neutral descriptions (e.g. 'quiet',
'slow Chinese music', 'reasonable'), handles negation and sarcasm, and
never classifies reviews solely from numeric star ratings.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

SentimentLabel = str  # "Positive" | "Negative" | "Neutral" | "Mixed" | "Uncertain"


class AspectSentimentSummary(BaseModel):
    """Per-aspect sentiment classification for a review or restaurant."""

    food: Optional[SentimentLabel] = None
    ambience: Optional[SentimentLabel] = None
    service: Optional[SentimentLabel] = None
    cleanliness: Optional[SentimentLabel] = None
    value: Optional[SentimentLabel] = None
    overall: SentimentLabel = "Neutral"


class ReviewSentimentResult(BaseModel):
    """Context-aware sentiment analysis of a single complete review."""

    overall: SentimentLabel = "Neutral"
    aspects: AspectSentimentSummary = Field(default_factory=AspectSentimentSummary)
    positive_signals: int = 0
    negative_signals: int = 0
    has_hygiene_warning: bool = False
    positive_clauses: List[str] = Field(default_factory=list)
    negative_clauses: List[str] = Field(default_factory=list)
    hygiene_warning_clauses: List[str] = Field(default_factory=list)
    matched_positive: List[str] = Field(default_factory=list)
    matched_negative: List[str] = Field(default_factory=list)


_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|hardly|barely|neither|nor|wasn't|weren't|isn't|aren't|didn't|don't|doesn't|couldn't|wouldn't|shouldn't|cannot|can't)\b",
    re.IGNORECASE,
)

_SARCASM_NEG_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:yeah right|as if)\b", re.IGNORECASE),
    re.compile(r"\b(?:great|awesome|lovely|amazing)\s+(?:if you (?:love|like|enjoy)|way to waste)\b", re.IGNORECASE),
    re.compile(r"\b(?:loved|enjoyed)\s+(?:waiting|the wait|cold food|stale)\b", re.IGNORECASE),
    re.compile(r"\b(?:best|great)\s+place\s+to\s+(?:waste|regret|avoid)\b", re.IGNORECASE),
)

# Neutral descriptors that must NOT be treated as negative complaints
_NEUTRAL_SAFE_PHRASES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bslow\s+(?:\w+\s+)?music\b", re.IGNORECASE),
    re.compile(r"\bsoft\s+(?:\w+\s+)?music\b", re.IGNORECASE),
    re.compile(r"\bbackground\s+music\b", re.IGNORECASE),
)

_ASPECT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "food": ("food", "dish", "dishes", "taste", "tasty", "meal", "biryani", "pizza", "pasta", "curry", "noodles", "chinese", "menu", "portion", "portions", "fresh", "flavor", "flavour", "cooked", "dessert", "desserts", "starter", "starters", "breakfast", "lunch", "dinner"),
    "ambience": ("ambience", "ambiance", "atmosphere", "vibe", "interior", "decor", "lighting", "music", "seating", "quiet", "peaceful", "cozy", "rooftop", "place", "setting"),
    "service": ("service", "staff", "waiter", "waiters", "server", "servers", "host", "manager", "hospitality", "wait", "waiting", "order", "served", "attentive", "rude", "delay", "delayed"),
    "cleanliness": ("clean", "cleanliness", "hygiene", "hygienic", "tidy", "neat", "dirty", "unclean", "unhygienic", "filthy", "messy", "smelly", "washroom", "restroom", "cockroach", "bugs"),
    "value": ("value", "price", "prices", "pricing", "cost", "expensive", "pricey", "overpriced", "affordable", "cheap", "budget", "worth", "money", "bill", "reasonable"),
}

_HYGIENE_SAFETY_TERMS: Tuple[str, ...] = (
    "rat", "rats", "rodent", "rodents", "mouse", "mice",
    "cockroach", "cockroaches", "insect", "insects", "pest", "pests",
    "fly", "flies", "mosquito", "mosquitoes", "worm", "worms", "lizard",
    "dirty", "unclean", "unhygienic", "filthy", "smelly", "contaminated",
    "food poisoning", "spoiled", "stale", "hair in food",
    "dirty table", "dirty tables", "unclean kitchen", "poor hygiene",
)

_POSITIVE_TERMS: Tuple[str, ...] = (
    "awesome", "amazing", "excellent", "delicious", "tasty", "yummy", "fresh",
    "flavorful", "flavourful", "authentic", "mouthwatering", "good", "great",
    "nice", "lovely", "beautiful", "pleasant", "cozy", "cosy", "warm",
    "comfortable", "attentive", "courteous", "polite", "friendly", "prompt",
    "fast", "quick", "clean", "hygienic", "spotless", "neat", "tidy",
    "affordable", "worth", "loved", "love", "enjoyed", "fantastic", "wonderful",
    "superb", "best", "impressed", "welcoming", "peaceful", "reasonable", "decent",
)

_NEGATIVE_TERMS: Tuple[str, ...] = (
    "bad", "poor", "worst", "terrible", "horrible", "awful", "disappointing",
    "disappointed", "tasteless", "bland", "stale", "cold", "soggy", "oily",
    "burnt", "undercooked", "overcooked", "salty", "inedible", "spoiled",
    "rude", "arrogant", "inattentive", "unfriendly", "unprofessional",
    "delayed", "late", "dirty", "unclean", "unhygienic", "filthy", "smelly",
    "cockroach", "cockroaches", "bugs", "rat", "rats", "rodent", "rodents",
    "mouse", "mice", "insect", "insects", "pest", "pests", "contaminated",
    "overpriced", "expensive", "pricey", "waste",
    "pathetic", "mediocre", "noisy", "loud", "cramped", "avoid", "regret",
    "unpleasant", "average",  # handled contextually below!
)

# Phrases that are genuinely negative for service/wait (kept separate from 'slow music')
_NEGATIVE_PHRASES: Tuple[str, ...] = (
    "slow service", "service is slow", "service was slow", "very slow",
    "too slow", "long wait", "waiting time", "waited for", "not worth",
    "waste of money", "never going back", "not good", "not great",
    "not fresh", "not clean", "not tasty", "nothing special",
)


def _split_clauses(text: str) -> List[str]:
    parts = re.split(r"(?:\bbut\b|\bhowever\b|\balthough\b|\bthough\b|[.;!\n]+)", text, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p and p.strip()]


def _has_word(text_low: str, term: str) -> bool:
    return bool(re.search(rf"\b{re.escape(term)}\b", text_low))


def _combine_polarity(pos_count: int, neg_count: int) -> Optional[SentimentLabel]:
    if pos_count > 0 and neg_count > 0:
        return "Mixed"
    if pos_count > 0:
        return "Positive"
    if neg_count > 0:
        return "Negative"
    return None


def analyze_review_sentiment(
    text: Optional[str],
    rating_hint: Optional[float] = None,
) -> ReviewSentimentResult:
    """Analyze a complete review text into Positive, Negative, Neutral, Mixed, or Uncertain."""
    raw = (text or "").strip()
    if not raw:
        return ReviewSentimentResult(overall="Uncertain", aspects=AspectSentimentSummary(overall="Uncertain"))

    # Strip neutral-safe phrases like "slow Chinese music" before scanning for "slow"
    sanitized_for_scan = raw
    for pat in _NEUTRAL_SAFE_PHRASES:
        sanitized_for_scan = pat.sub(" background music ", sanitized_for_scan)

    # Check sarcasm / negative-context positive patterns across the full review
    if any(pat.search(sanitized_for_scan) for pat in _SARCASM_NEG_PATTERNS):
        return ReviewSentimentResult(
            overall="Negative",
            aspects=AspectSentimentSummary(overall="Negative"),
            positive_signals=0,
            negative_signals=2,
            matched_negative=["sarcastic_or_negative_context"],
        )

    clauses = _split_clauses(sanitized_for_scan)
    aspect_counts: Dict[str, List[int]] = {k: [0, 0] for k in _ASPECT_KEYWORDS}
    pos_hits: List[str] = []
    neg_hits: List[str] = []
    pos_clauses: List[str] = []
    neg_clauses: List[str] = []
    hygiene_clauses: List[str] = []
    has_hygiene = False
    total_pos = 0
    total_neg = 0

    for clause in clauses:
        low = clause.lower()
        has_negation = bool(_NEGATION_RE.search(low))
        clause_aspects = [
            asp for asp, kws in _ASPECT_KEYWORDS.items() if any(_has_word(low, kw) for kw in kws)
        ]

        c_pos = 0
        c_neg = 0
        c_hygiene = False

        for h_term in _HYGIENE_SAFETY_TERMS:
            if (" " in h_term and h_term in low) or (" " not in h_term and _has_word(low, h_term)):
                if not (has_negation and h_term in ("dirty", "unclean", "unhygienic")):
                    c_hygiene = True
                    has_hygiene = True
                    c_neg += 2
                    neg_hits.append(h_term)

        for phrase in _NEGATIVE_PHRASES:
            if phrase in low:
                c_neg += 1
                neg_hits.append(phrase)

        for term in _POSITIVE_TERMS:
            if _has_word(low, term):
                # "reasonable" / "quiet" in neutral/calm contexts are not negative
                if has_negation:
                    c_neg += 1
                    neg_hits.append(f"not {term}")
                else:
                    c_pos += 1
                    pos_hits.append(term)

        for term in _NEGATIVE_TERMS:
            if term == "average":
                # Treat standalone "average" as neutral unless paired with negative complaint words
                continue
            if _has_word(low, term):
                if has_negation and term in ("bad", "poor", "expensive", "pricey", "noisy", "loud"):
                    c_pos += 1
                    pos_hits.append(f"not {term}")
                else:
                    c_neg += 1
                    neg_hits.append(term)

        # Contextual check for "slow" only when referring to service/wait/food delivery
        if _has_word(low, "slow") and any(w in low for w in ("service", "staff", "wait", "order", "delivery", "kitchen")):
            c_neg += 1
            neg_hits.append("slow service")

        if c_hygiene:
            aspect_counts["cleanliness"][1] += 2
            hygiene_clauses.append(clause if clause.endswith((".", "!", "?")) else f"{clause}.")

        if c_neg > 0:
            neg_clauses.append(clause if clause.endswith((".", "!", "?")) else f"{clause}.")
        elif c_pos > 0:
            pos_clauses.append(clause if clause.endswith((".", "!", "?")) else f"{clause}.")

        total_pos += c_pos
        total_neg += c_neg

        target_aspects = clause_aspects if clause_aspects else []
        for asp in target_aspects:
            aspect_counts[asp][0] += c_pos
            aspect_counts[asp][1] += c_neg

    overall = _combine_polarity(total_pos, total_neg)
    if has_hygiene:
        overall = "Mixed" if total_pos > 0 else "Negative"
    if overall is None:
        word_count = len(re.findall(r"[A-Za-z0-9]+", raw))
        overall = "Uncertain" if word_count < 4 else "Neutral"

    # Protect against 1-star reviews ever being labelled Positive
    if rating_hint is not None and rating_hint <= 1.5 and overall in ("Positive", "Neutral", "Uncertain"):
        overall = "Negative" if total_neg > 0 else "Uncertain"

    aspects = AspectSentimentSummary(
        food=_combine_polarity(*aspect_counts["food"]),
        ambience=_combine_polarity(*aspect_counts["ambience"]),
        service=_combine_polarity(*aspect_counts["service"]),
        cleanliness=_combine_polarity(*aspect_counts["cleanliness"]),
        value=_combine_polarity(*aspect_counts["value"]),
        overall=overall,
    )

    return ReviewSentimentResult(
        overall=overall,
        aspects=aspects,
        positive_signals=total_pos,
        negative_signals=total_neg,
        has_hygiene_warning=has_hygiene,
        positive_clauses=pos_clauses,
        negative_clauses=neg_clauses,
        hygiene_warning_clauses=hygiene_clauses,
        matched_positive=list(dict.fromkeys(pos_hits)),
        matched_negative=list(dict.fromkeys(neg_hits)),
    )


def safe_preserve_review_snippet(text: str, max_chars: int = 360) -> str:
    """Preserve original review text without truncating mid-word or dropping short sentiment."""
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return (cut or cleaned[:max_chars]) + "..."
