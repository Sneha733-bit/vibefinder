"""Deterministic guardrails and advanced VibeFinder features (Phase 7).

Implements:
- Deterministic recommendation validation & prohibited-claim sanitization
- Feature A: Emotion x Occasion Intelligence
- Feature B: Vibe Truth Detector (positive/negative conflict & complaint detection)
- Feature C: Vibe DNA Card
- Feature D: Hidden Gems
- Feature E: Vibe Rescue
- Deterministic fallback recommendations when Groq is unavailable
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

from app.config import Settings, get_settings
from app.models.recommendation import (
    EmotionOccasionSignal,
    HiddenGemCandidate,
    RecommendationResponse,
    RestaurantRecommendation,
    VibeDNACard,
    VibeRescueAlternative,
    VibeRescueResponse,
    VibeTruthReport,
)
from app.services.location_intelligence import (
    extract_location_intent,
    matches_requested_location,
)
from app.services.occasion_intelligence import (
    detect_occasion_intent,
    evaluate_occasion_evidence,
)
from app.services.sentiment_intelligence import (
    analyze_review_sentiment,
    safe_preserve_review_snippet,
)
from app.services.recommendation_service import RecommendationService
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

# Experience themes matched strictly against retrieved review text
THEME_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "peaceful / quiet": ("quiet", "peaceful", "calm", "serene", "silent", "soothing"),
    "noisy / loud": ("noisy", "loud", "crowded", "chaos", "chaotic", "deafening"),
    "cozy / romantic": ("cozy", "romantic", "intimate", "candle", "warm lighting", "date"),
    "family-friendly / spacious": ("family", "kids", "all ages", "spacious", "parents"),
    "group / celebration": ("birthday", "anniversary", "celebration", "group", "friends", "party"),
    "slow service / wait": ("slow service", "wait time", "waiting", "delayed", "late service", "long wait"),
    "attentive service": ("attentive", "courteous", "polite staff", "quick service", "friendly staff"),
    "cramped seating": ("cramped", "congested", "tight space", "no space"),
    "affordable / value": ("affordable", "budget", "reasonable", "value for money", "pocket friendly"),
    "expensive / pricey": ("expensive", "overpriced", "pricey", "costly"),
}

NEGATIVE_THEMES = {"noisy / loud", "slow service / wait", "cramped seating", "expensive / pricey"}

OCCASION_THEME_EXPECTATIONS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    # occasion_lower -> (supporting_themes, conflicting_themes)
    "birthday": (("group / celebration", "attentive service", "cozy / romantic"), ("cramped seating", "slow service / wait")),
    "anniversary": (("cozy / romantic", "peaceful / quiet", "attentive service"), ("noisy / loud", "cramped seating")),
    "vacation / trip": (("attentive service", "cozy / romantic", "affordable / value"), ("slow service / wait",)),
    "family outing": (("family-friendly / spacious", "peaceful / quiet", "attentive service"), ("noisy / loud", "cramped seating")),
    "friends' meetup": (("group / celebration", "affordable / value", "attentive service"), ("slow service / wait",)),
    "date night": (("cozy / romantic", "peaceful / quiet", "attentive service"), ("noisy / loud", "cramped seating")),
    "casual dining": (("affordable / value", "attentive service", "cozy / romantic"), ("slow service / wait",)),
    "business meeting": (("peaceful / quiet", "attentive service"), ("noisy / loud", "cramped seating", "slow service / wait")),
}

_PROHIBITED_CLAIM_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(table(?:s)?\s+(?:is|are)\s+available\s+(?:right\s+now|now|today))\b", re.I),
    re.compile(r"\b(currently\s+open|open\s+right\s+now|live\s+availability)\b", re.I),
    re.compile(r"\b(book\s+a\s+table\s+here|click\s+to\s+book)\b", re.I),
    re.compile(r"\b(guaranteed\s+to\s+satisfy|100%\s+perfect)\b", re.I),
)


_MOJIBAKE_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    ("â€™", "'"),
    ("â€˜", "'"),
    ("â€œ", '"'),
    ("â€\x9d", '"'),
    ("â€“", "–"),
    ("â€”", "—"),
    ("â€¦", "…"),
    ("â‚¹", "₹"),
    ("Ã©", "é"),
    ("Ã¨", "è"),
    ("Ã¡", "á"),
    ("Ã±", "ñ"),
    ("Ã¼", "ü"),
    ("Ã¶", "ö"),
    ("Â ", " "),
    ("Â", ""),
)


def fix_mojibake(text: Optional[str]) -> Optional[str]:
    """Repair common UTF-8/cp1252/Latin-1 mojibake sequences without altering valid UTF-8."""
    if text is None:
        return None
    s = str(text)
    if any(marker in s for marker in ("Ã", "â€", "â‚", "Â")):
        for enc in ("cp1252", "latin-1"):
            try:
                s = s.encode(enc).decode("utf-8")
                break
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
    for bad, good in _MOJIBAKE_REPLACEMENTS:
        if bad in s:
            s = s.replace(bad, good)
    return s


def sanitize_user_facing_text(text: Optional[str]) -> Optional[str]:
    """Strip internal chunk IDs, repair mojibake, and remove prohibited claims."""
    cleaned = sanitize_prohibited_claims(text)
    if cleaned is None:
        return None
    cleaned = re.sub(r"\s*\[[0-9a-zA-Z_-]{6,64}\]\s*", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return fix_mojibake(cleaned)


def sanitize_prohibited_claims(text: Optional[str]) -> Optional[str]:
    """Strip unsupported live-availability, booking, or perfection claims."""
    if text is None:
        return None
    cleaned = text
    for pat in _PROHIBITED_CLAIM_PATTERNS:
        cleaned = pat.sub("[unverified claim removed]", cleaned)
    return cleaned


def extract_review_themes(review_chunks: List[RetrievedChunk]) -> Tuple[List[str], Dict[str, int]]:
    """Extract experience themes and per-theme chunk counts strictly from review text."""
    theme_counts: Dict[str, int] = {}
    for ch in review_chunks:
        low = (ch.document or "").lower()
        for theme, keywords in THEME_KEYWORDS.items():
            if any(kw in low for kw in keywords):
                theme_counts[theme] = theme_counts.get(theme, 0) + 1
    themes = sorted(theme_counts.keys(), key=lambda t: (-theme_counts[t], t))
    return themes, theme_counts


def _classify_chunks_4way(
    review_chunks: List[RetrievedChunk],
) -> Tuple[List[str], List[str], List[str], List[str], List[str]]:
    """Classify complete review chunks into Positive, Negative, Neutral, and Mixed using context."""
    pos_snippets: List[str] = []
    neg_snippets: List[str] = []
    neutral_snippets: List[str] = []
    mixed_snippets: List[str] = []
    all_ids: List[str] = []

    for ch in review_chunks:
        all_ids.append(ch.chunk_id)
        doc = fix_mojibake((ch.document or "").replace("Customer Reviews:\n", "").strip()) or ""
        if not doc:
            continue
        snippet = safe_preserve_review_snippet(doc, 320)
        sent = analyze_review_sentiment(doc)
        if sent.overall == "Positive":
            pos_snippets.append(snippet)
        elif sent.overall == "Negative":
            neg_snippets.append(snippet)
        elif sent.overall == "Mixed":
            mixed_snippets.append(snippet)
            if sent.positive_clauses:
                pos_snippets.append(safe_preserve_review_snippet(" ".join(sent.positive_clauses), 320))
            if sent.hygiene_warning_clauses:
                neg_snippets.append(safe_preserve_review_snippet(" ".join(sent.hygiene_warning_clauses), 320))
            elif sent.negative_clauses:
                neg_snippets.append(safe_preserve_review_snippet(" ".join(sent.negative_clauses), 320))
        else:
            neutral_snippets.append(snippet)

    return pos_snippets, neg_snippets, neutral_snippets, mixed_snippets, list(dict.fromkeys(all_ids))


def _summarize_chunks_by_sentiment(
    review_chunks: List[RetrievedChunk],
) -> Tuple[List[str], List[str], List[str]]:
    """Separate retrieved review excerpts into positive and negative signals without mislabeling neutral/positive text."""
    pos_snippets, neg_snippets, _, _, all_ids = _classify_chunks_4way(review_chunks)
    return pos_snippets, neg_snippets, all_ids


def build_emotion_occasion_signal(
    user_query: str,
    occasion: Optional[str],
    candidate: RestaurantRetrievalResult,
) -> EmotionOccasionSignal:
    """Feature A: Match query + occasion against review-derived themes (never verified labels)."""
    effective_occasion = detect_occasion_intent(user_query, occasion)
    if not candidate.review_chunks:
        return EmotionOccasionSignal(
            occasion=effective_occasion,
            extracted_themes=[],
            suitability_status="unknown",
            evidence_level="none",
            explanation="Insufficient customer review text in the retrieved results to assess experience or occasion fit.",
        )

    themes, _ = extract_review_themes(candidate.review_chunks)
    if effective_occasion:
        occ_eval = evaluate_occasion_evidence(
            effective_occasion,
            [ch.document for ch in candidate.review_chunks],
        )
        if occ_eval.evidence_level == "none":
            return EmotionOccasionSignal(
                occasion=effective_occasion,
                extracted_themes=themes,
                suitability_status="unknown",
                evidence_level="none",
                explanation=occ_eval.explanation,
            )
        mapped_status = "caution" if occ_eval.conflict_detected else "aligned"
        return EmotionOccasionSignal(
            occasion=effective_occasion,
            extracted_themes=themes,
            suitability_status=mapped_status,
            evidence_level=occ_eval.evidence_level,
            explanation=occ_eval.explanation,
        )

    if not themes:
        return EmotionOccasionSignal(
            occasion=None,
            extracted_themes=[],
            suitability_status="unknown",
            evidence_level="none",
            explanation="Retrieved reviews do not contain clear atmosphere or occasion cues for this request.",
        )

    query_low = (user_query or "").lower()
    has_conflict = ("quiet" in query_low or "peaceful" in query_low) and ("noisy / loud" in themes)
    has_support = any(t not in NEGATIVE_THEMES for t in themes)

    if has_conflict:
        status = "caution"
        explanation = (
            f"AI-inferred from review text: themes ({', '.join(themes)}) include signals "
            f"that may conflict with your requested experience."
        )
    elif has_support:
        status = "aligned"
        explanation = (
            f"AI-inferred from review text: retrieved reviews mention themes ({', '.join(themes)}) "
            f"consistent with your request."
        )
    else:
        status = "unknown"
        explanation = "Retrieved review themes do not clearly confirm suitability for this request."

    return EmotionOccasionSignal(
        occasion=None,
        extracted_themes=themes,
        suitability_status=status,
        evidence_level="none",
        explanation=explanation,
    )


def build_vibe_truth_report(
    user_query: str,
    candidate: RestaurantRetrievalResult,
) -> VibeTruthReport:
    """Feature B: Surface conflicts and repeated complaints across positive/negative reviews."""
    if not candidate.review_chunks:
        return VibeTruthReport(
            has_conflict=False,
            status="insufficient_evidence",
            conflict_summary="No customer review chunks were retrieved to verify vibe consistency.",
            source_chunk_ids=[ch.chunk_id for ch in candidate.profile_chunks],
        )

    pos_snippets, neg_snippets, chunk_ids = _summarize_chunks_by_sentiment(candidate.review_chunks)
    themes, theme_counts = extract_review_themes(candidate.review_chunks)

    repeated_complaints = [
        f"{theme} (mentioned across {cnt} retrieved review chunks)"
        for theme, cnt in sorted(theme_counts.items())
        if theme in NEGATIVE_THEMES and cnt >= 2
    ]

    query_low = (user_query or "").lower()
    query_conflict = ("quiet" in query_low or "peaceful" in query_low) and "noisy / loud" in themes

    if pos_snippets and (neg_snippets or repeated_complaints or query_conflict):
        status = "conflict_detected"
        has_conflict = True
        summary = (
            "Conflicting signals detected: retrieved reviews contain both positive highlights "
            "and cautionary/negative feedback."
        )
        if repeated_complaints:
            summary += f" Repeated complaints: {'; '.join(repeated_complaints)}."
    elif pos_snippets and not neg_snippets:
        status = "positive_only"
        has_conflict = query_conflict
        summary = (
            "Retrieved reviews are positive; however, a small sample does not guarantee "
            "every aspect is ideal and no negative signals were present in this sample."
        )
    elif neg_snippets and not pos_snippets:
        status = "negative_only"
        has_conflict = True
        summary = "Retrieved reviews contain predominantly negative or cautionary signals."
    else:
        status = "insufficient_evidence"
        has_conflict = False
        summary = "Retrieved evidence is too limited to evaluate vibe conflicts."

    return VibeTruthReport(
        has_conflict=has_conflict,
        status=status,
        positive_signals=pos_snippets[:3],
        negative_signals=neg_snippets[:3],
        repeated_complaints=repeated_complaints,
        conflict_summary=summary,
        source_chunk_ids=chunk_ids,
    )


def build_vibe_dna_card(
    candidate: RestaurantRetrievalResult,
    rec: RestaurantRecommendation,
    emotion_signal: EmotionOccasionSignal,
) -> VibeDNACard:
    """Feature C: Assemble structured Vibe DNA Card strictly from retrieved metadata & reviews."""
    themes, _ = extract_review_themes(candidate.review_chunks)
    return VibeDNACard(
        restaurant_name=candidate.restaurant_name,
        cuisine=candidate.cuisine,
        location=candidate.location,
        address=candidate.address,
        listed_in_city=candidate.listed_in_city,
        cost=candidate.cost,
        dataset_rating=candidate.rating,
        review_count=candidate.review_count,
        main_experience_themes=themes,
        positive_evidence_summary=rec.positive_evidence,
        negative_evidence_summary=rec.negative_evidence,
        occasion_compatibility=emotion_signal.explanation,
        evidence_confidence=rec.evidence_confidence,
        source_chunk_ids=rec.source_chunk_ids,
    )


def select_hidden_gem(
    candidates: List[RestaurantRetrievalResult],
    recommended_ids: set[str],
    max_reviews: int = 15,
    min_rating: float = 3.8,
    min_similarity: float = 0.40,
) -> Optional[HiddenGemCandidate]:
    """Feature D: Identify a lesser-reviewed restaurant with genuine supporting review evidence."""
    eligible: List[RestaurantRetrievalResult] = []
    for c in candidates:
        rc = c.review_count
        if rc is None or rc < 1 or rc > max_reviews:
            continue
        if len(c.review_chunks) < 1:
            continue
        if c.best_similarity < min_similarity:
            continue
        if c.rating is not None and c.rating < min_rating:
            continue
        # Prefer candidates not already in top 1 slot, or allow if eligible
        eligible.append(c)

    if not eligible:
        return None

    # Prefer a lesser-reviewed restaurant not already #1, sorted by similarity & rating
    non_top = [c for c in eligible if c.restaurant_id not in recommended_ids]
    chosen = (non_top or eligible)[0]
    chunk_ids = [ch.chunk_id for ch in [*chosen.review_chunks, *chosen.profile_chunks][:4]]

    return HiddenGemCandidate(
        restaurant_id=chosen.restaurant_id,
        restaurant_name=chosen.restaurant_name,
        location=chosen.location,
        address=chosen.address,
        listed_in_city=chosen.listed_in_city,
        cuisine=chosen.cuisine,
        cost=chosen.cost,
        rating=chosen.rating,
        review_count=int(chosen.review_count or len(chosen.review_chunks)),
        best_similarity=chosen.best_similarity,
        qualification_reason=(
            f"Matches your query (cosine similarity {chosen.best_similarity:.2f}) with "
            f"{len(chosen.review_chunks)} supporting review chunk(s)"
            + (f" and dataset rating {chosen.rating}/5" if chosen.rating is not None else "")
            + f" while having only {chosen.review_count} unique dataset reviews."
        ),
        limited_evidence_note=(
            f"Limited review volume ({chosen.review_count} unique reviews in dataset); "
            "treat suitability as indicative rather than exhaustive."
        ),
        source_chunk_ids=chunk_ids,
    )


def build_vibe_rescue(
    retrieval_response: RetrievalResponse,
    reason: str,
    min_alternative_similarity: float = 0.22,
) -> VibeRescueResponse:
    """Feature E: Return closest evidence-supported alternatives when strong matches fail."""
    alternatives: List[VibeRescueAlternative] = []
    seen_keys: set[tuple[str, str]] = set()
    for c in retrieval_response.results:
        if len(alternatives) >= 3:
            break
        if c.best_similarity < min_alternative_similarity:
            continue
        if not c.profile_chunks and not c.review_chunks:
            continue
        dedup_key = (
            (c.restaurant_name or "").strip().lower(),
            (c.location or "").strip().lower(),
        )
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        pos_snips, neg_snips, chunk_ids = _summarize_chunks_by_sentiment(c.review_chunks)
        if not chunk_ids:
            chunk_ids = [ch.chunk_id for ch in c.profile_chunks[:2]]

        alternatives.append(
            VibeRescueAlternative(
                restaurant_id=c.restaurant_id,
                restaurant_name=c.restaurant_name,
                location=c.location,
                address=c.address,
                listed_in_city=c.listed_in_city,
                latitude=c.latitude,
                longitude=c.longitude,
                cuisine=c.cuisine,
                cost=c.cost,
                rating=c.rating,
                best_similarity=c.best_similarity,
                mismatch_explanation=(
                    f"Partial match (similarity {c.best_similarity:.2f}); "
                    + (
                        "limited customer review evidence in retrieved sample."
                        if not c.review_chunks
                        else "does not strongly satisfy all requested vibe/filter constraints."
                    )
                ),
                positive_evidence=sanitize_user_facing_text(pos_snips[0]) if pos_snips else None,
                negative_evidence=sanitize_user_facing_text(neg_snips[0]) if neg_snips else None,
                source_chunk_ids=chunk_ids[:3],
            )
        )

    relaxation = (
        "Try clearing or relaxing a filter (e.g., location, budget, or minimum rating) "
        "or describing your desired experience in broader terms."
    )
    return VibeRescueResponse(
        triggered=bool(alternatives),
        reason=reason,
        suggested_relaxation=relaxation,
        alternatives=alternatives,
    )


def build_deterministic_fallback(
    user_query: str,
    occasion: Optional[str],
    retrieval_response: RetrievalResponse,
    error_message: str,
    similarity_threshold: float = 0.35,
) -> RecommendationResponse:
    """Build validated evidence-only fallback recommendations when Groq is unavailable."""
    strong_candidates = [
        c for c in retrieval_response.results
        if c.best_similarity >= similarity_threshold and (c.review_chunks or c.profile_chunks)
    ]

    if not strong_candidates:
        rescue = build_vibe_rescue(
            retrieval_response,
            reason=f"{error_message} Additionally, no strong semantic matches met the similarity threshold ({similarity_threshold}).",
        )
        return RecommendationResponse(
            status="insufficient_evidence",
            user_query=user_query,
            occasion=occasion,
            recommendations=[],
            insufficient_evidence_reason=rescue.reason,
            error_message=error_message,
            vibe_rescue=rescue,
        )

    effective_occasion = detect_occasion_intent(user_query, occasion)
    effective_location = extract_location_intent(user_query)
    recs: List[RestaurantRecommendation] = []
    seen_branch_keys: set[tuple[str, str]] = set()
    for c in strong_candidates:
        if effective_location and not matches_requested_location(
            effective_location,
            location=c.location,
            address=c.address,
            listed_in_city=c.listed_in_city,
        ):
            continue
        branch_key = (
            (c.restaurant_name or "").strip().lower(),
            (c.location or c.address or "").strip().lower(),
        )
        if branch_key in seen_branch_keys:
            continue
        emo = build_emotion_occasion_signal(user_query, effective_occasion, c)
        if effective_occasion and (emo.suitability_status == "unknown" or emo.evidence_level == "none"):
            continue
        seen_branch_keys.add(branch_key)
        pos_snips, neg_snips, neutral_snips, mixed_snips, chunk_ids = _classify_chunks_4way(c.review_chunks)
        if not chunk_ids:
            chunk_ids = [ch.chunk_id for ch in c.profile_chunks[:2]]

        truth = build_vibe_truth_report(user_query, c)
        confidence = "medium" if len(c.review_chunks) >= 2 else ("low" if c.review_chunks else "insufficient")
        overall_cat = (
            "Mixed"
            if (mixed_snips or (pos_snips and neg_snips))
            else ("Negative" if neg_snips and not pos_snips else ("Positive" if pos_snips else "Neutral"))
        )

        rec = RestaurantRecommendation(
            restaurant_id=c.restaurant_id,
            restaurant_name=fix_mojibake(c.restaurant_name) or c.restaurant_name,
            rating=c.rating,
            cost=c.cost,
            cuisine=fix_mojibake(c.cuisine),
            location=fix_mojibake(c.location),
            address=fix_mojibake(c.address),
            listed_in_city=fix_mojibake(c.listed_in_city),
            latitude=c.latitude,
            longitude=c.longitude,
            match_reason=sanitize_user_facing_text(
                f"Ranked via semantic retrieval (cosine similarity {c.best_similarity:.2f}) "
                "using retrieved profile and customer review evidence."
            ) or "",
            positive_evidence=sanitize_user_facing_text(
                pos_snips[0]
                if pos_snips
                else (
                    mixed_snips[0]
                    if mixed_snips
                    else (neutral_snips[0] if neutral_snips else "Profile metadata matched query; no positive review excerpts retrieved.")
                )
            ) or "",
            negative_evidence=sanitize_user_facing_text(neg_snips[0]) if neg_snips else None,
            neutral_evidence=sanitize_user_facing_text(neutral_snips[0]) if neutral_snips else None,
            mixed_evidence=sanitize_user_facing_text(mixed_snips[0]) if mixed_snips else None,
            sentiment_category=overall_cat,
            occasion_suitability=sanitize_user_facing_text(emo.explanation) or "",
            evidence_confidence=confidence,
            source_chunk_ids=chunk_ids[:4],
            emotion_occasion=emo,
            vibe_truth=truth,
        )
        rec.vibe_dna = build_vibe_dna_card(c, rec, emo)
        recs.append(rec)

    if effective_occasion:
        recs.sort(key=lambda r: 1 if (r.emotion_occasion and r.emotion_occasion.evidence_level == "explicit") else 0, reverse=True)
    recs = recs[:3]

    if (effective_occasion or effective_location) and not recs:
        reason = (
            f"I couldn't find restaurants in {effective_location} in our current dataset. "
            "I don't want to recommend restaurants from a different city. Please try a supported location."
            if effective_location
            else f"No retrieved restaurants had confirmed or indirect {effective_occasion} evidence in customer reviews."
        )
        return RecommendationResponse(
            status="insufficient_evidence",
            user_query=user_query,
            occasion=effective_occasion,
            recommendations=[],
            insufficient_evidence_reason=reason,
            model_used=None,
            error_message=error_message,
            vibe_rescue=None,
        )

    return RecommendationResponse(
        status="fallback",
        user_query=user_query,
        occasion=effective_occasion,
        recommendations=recs,
        insufficient_evidence_reason="Generated deterministically from retrieved evidence while Groq AI was unavailable.",
        model_used=None,
        error_message=error_message,
    )


class GuardedRecommendationService:
    """Phase 7 orchestrator combining Groq recommendations with deterministic guardrails and Features A-E."""

    def __init__(
        self,
        recommendation_service: Optional[RecommendationService] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.recommendation_service = recommendation_service or RecommendationService(settings=self.settings)

    def recommend(
        self,
        user_query: str,
        occasion: Optional[str],
        retrieval_response: RetrievalResponse,
        language: str = "en",
    ) -> RecommendationResponse:
        """Run retrieval gate, Groq generation or deterministic fallback, validation, and Features A-E."""
        clean_query = (user_query or "").strip()
        clean_occasion = (occasion or "").strip() or None
        sim_threshold = self.settings.SIMILARITY_THRESHOLD

        # Gate 1: Empty / no matches / below similarity threshold -> Vibe Rescue or insufficient_evidence
        if (
            retrieval_response.status in ("empty_query", "no_matches", "low_similarity")
            or not retrieval_response.results
            or retrieval_response.results[0].best_similarity < sim_threshold
        ):
            reason = (
                retrieval_response.message
                or f"No retrieved restaurant met the similarity threshold ({sim_threshold})."
            )
            rescue = build_vibe_rescue(retrieval_response, reason=reason)
            return RecommendationResponse(
                status="insufficient_evidence",
                user_query=clean_query,
                occasion=clean_occasion,
                recommendations=[],
                insufficient_evidence_reason=reason,
                vibe_rescue=rescue,
            )

        candidate_map: Dict[str, RestaurantRetrievalResult] = {
            r.restaurant_id: r for r in retrieval_response.results
        }

        # Run Phase 6 Groq service
        try:
            raw_resp = self.recommendation_service.generate_recommendations(
                user_query=clean_query,
                occasion=clean_occasion,
                retrieval_response=retrieval_response,
                language=language,
            )
        except TypeError:
            # Backward-compatible with mocked test services that do not accept `language`
            raw_resp = self.recommendation_service.generate_recommendations(
                user_query=clean_query,
                occasion=clean_occasion,
                retrieval_response=retrieval_response,
            )

        # Gate 2: Deterministic fallback when Groq is unavailable/errors
        if raw_resp.status in ("fallback", "error"):
            fallback_resp = build_deterministic_fallback(
                user_query=clean_query,
                occasion=clean_occasion,
                retrieval_response=retrieval_response,
                error_message=raw_resp.error_message or "AI generation unavailable.",
                similarity_threshold=sim_threshold,
            )
            rec_ids = {r.restaurant_id for r in fallback_resp.recommendations}
            fallback_resp.hidden_gem = select_hidden_gem(
                retrieval_response.results,
                recommended_ids=rec_ids,
                max_reviews=self.settings.HIDDEN_GEM_MAX_REVIEWS,
                min_rating=self.settings.HIDDEN_GEM_MIN_RATING,
                min_similarity=self.settings.HIDDEN_GEM_MIN_SIMILARITY,
            )
            return fallback_resp

        # Gate 3: Independent deterministic validation & enrichment of Groq output
        validated_recs: List[RestaurantRecommendation] = []
        seen_ids: set[str] = set()
        seen_branch_keys: set[tuple[str, str]] = set()
        warnings: List[str] = []

        for item in raw_resp.recommendations:
            if item.restaurant_id not in candidate_map:
                warnings.append(f"Rejected unknown restaurant_id '{item.restaurant_id}'.")
                continue
            if item.restaurant_id in seen_ids:
                warnings.append(f"Rejected duplicate restaurant_id '{item.restaurant_id}'.")
                continue

            source = candidate_map[item.restaurant_id]
            branch_key = (
                (source.restaurant_name or "").strip().lower(),
                (source.location or source.address or "").strip().lower(),
            )
            if branch_key in seen_branch_keys:
                warnings.append(f"Rejected duplicate branch '{source.restaurant_name}' ({source.location or 'N/A'}).")
                continue
            allowed_chunks = {ch.chunk_id for ch in [*source.profile_chunks, *source.review_chunks]}
            valid_chunks = [cid for cid in item.source_chunk_ids if cid in allowed_chunks]
            if not valid_chunks:
                if len(item.source_chunk_ids) > 0:
                    warnings.append(
                        f"Dropped unsupported source_chunk_ids for '{source.restaurant_id}'."
                    )
                valid_chunks = [ch.chunk_id for ch in [*source.review_chunks, *source.profile_chunks][:3]]

            if not valid_chunks:
                warnings.append(f"Rejected '{source.restaurant_id}' due to zero supporting chunks.")
                continue

            seen_ids.add(source.restaurant_id)
            seen_branch_keys.add(branch_key)

            effective_location = extract_location_intent(clean_query)
            if effective_location and not matches_requested_location(
                effective_location,
                location=source.location,
                address=source.address,
                listed_in_city=source.listed_in_city,
            ):
                warnings.append(
                    f"Excluded '{source.restaurant_id}' because its verified location does not match '{effective_location}'."
                )
                continue

            effective_occasion = detect_occasion_intent(clean_query, clean_occasion)
            emo = build_emotion_occasion_signal(clean_query, effective_occasion, source)
            if effective_occasion and (emo.suitability_status == "unknown" or emo.evidence_level == "none"):
                warnings.append(
                    f"Excluded '{source.restaurant_id}' because reviews lacked {effective_occasion}-specific or indirect celebration evidence."
                )
                continue
            truth = build_vibe_truth_report(clean_query, source)
            pos_snips, neg_snips, neutral_snips, mixed_snips, _ = _classify_chunks_4way(source.review_chunks)

            # Enforce negative evidence accuracy: never place positive/neutral reviews under negative evidence
            neg_ev = sanitize_user_facing_text(item.negative_evidence)
            if neg_ev:
                neg_check = analyze_review_sentiment(neg_ev)
                if neg_check.overall in ("Positive", "Neutral") and neg_check.negative_signals == 0:
                    neg_ev = None
            if truth.negative_signals and not neg_ev:
                neg_ev = sanitize_user_facing_text(truth.negative_signals[0])
                warnings.append(f"Attached omitted negative review evidence for '{source.restaurant_id}'.")

            overall_cat = (
                "Mixed"
                if (mixed_snips or (pos_snips and neg_snips))
                else ("Negative" if neg_snips and not pos_snips else ("Positive" if pos_snips else "Neutral"))
            )

            rec = RestaurantRecommendation(
                restaurant_id=source.restaurant_id,
                restaurant_name=fix_mojibake(source.restaurant_name) or source.restaurant_name,
                rating=source.rating,
                cost=source.cost,
                cuisine=fix_mojibake(source.cuisine),
                location=fix_mojibake(source.location),
                address=fix_mojibake(source.address),
                listed_in_city=fix_mojibake(source.listed_in_city),
                latitude=source.latitude,
                longitude=source.longitude,
                match_reason=sanitize_user_facing_text(item.match_reason) or "",
                positive_evidence=sanitize_user_facing_text(item.positive_evidence) or "",
                negative_evidence=neg_ev,
                neutral_evidence=sanitize_user_facing_text(neutral_snips[0]) if neutral_snips else None,
                mixed_evidence=sanitize_user_facing_text(mixed_snips[0]) if mixed_snips else None,
                sentiment_category=overall_cat,
                occasion_suitability=emo.explanation if effective_occasion else (sanitize_user_facing_text(item.occasion_suitability) or emo.explanation),
                evidence_confidence=item.evidence_confidence,
                source_chunk_ids=valid_chunks,
                emotion_occasion=emo,
                vibe_truth=truth,
            )
            rec.vibe_dna = build_vibe_dna_card(source, rec, emo)
            validated_recs.append(rec)

            if len(validated_recs) >= 3:
                break

        effective_occasion = detect_occasion_intent(clean_query, clean_occasion)
        effective_location = extract_location_intent(clean_query)
        if not validated_recs:
            if effective_location:
                reason = (
                    f"I couldn't find restaurants in {effective_location} in our current dataset. "
                    "I don't want to recommend restaurants from a different city. Please try a supported location."
                )
            elif effective_occasion:
                reason = f"No retrieved restaurants had confirmed or indirect {effective_occasion} evidence in customer reviews."
            else:
                reason = (
                    raw_resp.insufficient_evidence_reason
                    or "No recommendations remained after deterministic evidence validation."
                )
            rescue = None if (effective_occasion or effective_location) else build_vibe_rescue(retrieval_response, reason=reason)
            return RecommendationResponse(
                status="insufficient_evidence",
                user_query=clean_query,
                occasion=effective_occasion,
                recommendations=[],
                insufficient_evidence_reason=reason,
                model_used=raw_resp.model_used,
                vibe_rescue=rescue,
                guardrail_warnings=warnings,
            )

        hidden_gem = select_hidden_gem(
            retrieval_response.results,
            recommended_ids={r.restaurant_id for r in validated_recs},
            max_reviews=self.settings.HIDDEN_GEM_MAX_REVIEWS,
            min_rating=self.settings.HIDDEN_GEM_MIN_RATING,
            min_similarity=self.settings.HIDDEN_GEM_MIN_SIMILARITY,
        )

        return RecommendationResponse(
            status="ok",
            user_query=clean_query,
            occasion=clean_occasion,
            recommendations=validated_recs,
            insufficient_evidence_reason=raw_resp.insufficient_evidence_reason,
            model_used=raw_resp.model_used,
            hidden_gem=hidden_gem,
            guardrail_warnings=warnings,
        )
