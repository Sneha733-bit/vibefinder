"""Agent 4: Experience Intelligence Agent — analyses ambience, cleanliness, seating, staff, service, wait time."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from app.models.agentic import AspectAnalysisResult, ExtractedRestaurantEvidence
from app.services.i18n import msg_t
from app.services.sentiment_intelligence import analyze_review_sentiment, safe_preserve_review_snippet

_AMBIENCE_POS = (
    "ambience", "ambiance", "cozy", "cosy", "peaceful", "quiet", "calm",
    "romantic", "candlelight", "candlelit", "beautiful interior", "decor",
    "rooftop", "open air", "comfortable seating", "spacious", "pleasant atmosphere",
    "vibe", "aesthetic", "music",
)
_AMBIENCE_NEG = (
    "noisy", "loud", "cramped", "crowded", "uncomfortable seating",
    "bad ambience", "poor ambience", "stuffy", "dingy", "unpleasant atmosphere",
)

_SERVICE_POS = (
    "friendly staff", "polite", "courteous", "attentive", "quick service",
    "prompt service", "great service", "good service", "helpful", "warm hospitality",
    "fast service", "welcoming",
)
_SERVICE_NEG = (
    "rude", "slow service", "long wait", "waiting time", "waited", "inattentive",
    "unprofessional", "poor service", "bad service", "delayed", "ignored",
)

_CLEANLINESS_POS = ("clean", "hygienic", "neat", "well maintained", "spotless", "tidy")
_CLEANLINESS_NEG = ("dirty", "unclean", "unhygienic", "filthy", "messy", "smelly", "cockroach")


def _score_dimension(pos_count: int, neg_count: int) -> Optional[float]:
    total = pos_count + neg_count
    if total == 0:
        return None
    return round(min(5.0, max(1.0, 1.5 + 3.4 * (pos_count / total))), 2)


class ExperienceIntelligenceAgent:
    """Evaluates ambience, interior, cleanliness, seating, staff behaviour, service, and wait time."""

    name = "Experience Intelligence Agent"

    def analyze(self, restaurant: ExtractedRestaurantEvidence, language: str = "en") -> AspectAnalysisResult:
        pos_hits: List[str] = []
        neg_hits: List[str] = []
        chunk_ids: List[str] = []

        amb_pos = amb_neg = srv_pos = srv_neg = cln_pos = cln_neg = 0

        for item in restaurant.evidence_items:
            if item.chunk_type == "restaurant_profile":
                continue
            sent = analyze_review_sentiment(item.text)
            low = item.text.lower()

            ap = 1 if sent.aspects.ambience in ("Positive", "Mixed") else sum(1 for kw in _AMBIENCE_POS if kw in low)
            an = 1 if sent.aspects.ambience in ("Negative", "Mixed") else 0
            sp = 1 if sent.aspects.service in ("Positive", "Mixed") else 0
            sn = 1 if sent.aspects.service in ("Negative", "Mixed") else 0
            cp = 1 if sent.aspects.cleanliness in ("Positive", "Mixed") else 0
            cn = 1 if sent.aspects.cleanliness in ("Negative", "Mixed") else 0

            # Avoid treating neutral descriptors like 'quiet' or 'slow Chinese music' as negative
            if sent.overall in ("Positive", "Neutral") and sent.negative_signals == 0:
                an = sn = cn = 0

            amb_pos += ap
            amb_neg += an
            srv_pos += sp
            srv_neg += sn
            cln_pos += cp
            cln_neg += cn

            if ap + sp + cp > 0 or sent.overall == "Positive":
                pos_text = " ".join(sent.positive_clauses) if (sent.overall == "Mixed" and sent.positive_clauses) else item.text
                if not analyze_review_sentiment(pos_text).has_hygiene_warning:
                    pos_hits.append(safe_preserve_review_snippet(pos_text, 240))
                chunk_ids.append(item.chunk_id)
            if an + sn + cn > 0 or sent.has_hygiene_warning:
                neg_text = (
                    " ".join(sent.hygiene_warning_clauses or sent.negative_clauses)
                    if (sent.overall == "Mixed" and (sent.hygiene_warning_clauses or sent.negative_clauses))
                    else item.text
                )
                neg_hits.append(safe_preserve_review_snippet(neg_text, 240))
                chunk_ids.append(item.chunk_id)

        amb_score = _score_dimension(amb_pos, amb_neg)
        srv_score = _score_dimension(srv_pos, srv_neg)
        cln_score = _score_dimension(cln_pos, cln_neg)

        available = [s for s in (amb_score, srv_score, cln_score) if s is not None]
        if not available:
            return AspectAnalysisResult(
                restaurant_id=restaurant.restaurant_id,
                agent_name=self.name,
                aspect_score=None,
                sub_scores={"ambience": None, "service": None, "cleanliness": None},
                positive_evidence=[],
                negative_evidence=[],
                overall_assessment=msg_t(language, "insufficient_evidence"),
                confidence=0.0,
                has_sufficient_evidence=False,
                source_chunk_ids=[],
            )

        overall_score = round(sum(available) / len(available), 2)
        confidence = round(min(1.0, 0.35 + 0.15 * len(set(chunk_ids))), 2)

        parts: List[str] = []
        if amb_score is not None:
            parts.append(msg_t(language, "exp_pleasant") if amb_score >= 3.5 else msg_t(language, "exp_mixed_amb"))
        if srv_score is not None:
            parts.append(msg_t(language, "exp_good_srv") if srv_score >= 3.5 else msg_t(language, "exp_caution_srv"))
        if cln_score is not None:
            parts.append(msg_t(language, "exp_clean") if cln_score >= 3.5 else msg_t(language, "exp_dirty"))

        assessment = (
            msg_t(language, "exp_summary", parts=", ".join(parts))
            if parts
            else msg_t(language, "exp_summary", parts=msg_t(language, "exp_pleasant"))
        )

        return AspectAnalysisResult(
            restaurant_id=restaurant.restaurant_id,
            agent_name=self.name,
            aspect_score=overall_score,
            sub_scores={
                "ambience": amb_score,
                "service": srv_score,
                "cleanliness": cln_score,
            },
            positive_evidence=list(dict.fromkeys(pos_hits))[:2],
            negative_evidence=list(dict.fromkeys(neg_hits))[:2],
            overall_assessment=assessment,
            confidence=confidence,
            has_sufficient_evidence=True,
            source_chunk_ids=list(dict.fromkeys(chunk_ids)),
        )
