"""Agent 4: Experience Intelligence Agent — analyses ambience, cleanliness, seating, staff, service, wait time."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from app.models.agentic import AspectAnalysisResult, ExtractedRestaurantEvidence
from app.services.i18n import msg_t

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
            low = item.text.lower()

            ap = sum(1 for kw in _AMBIENCE_POS if kw in low)
            an = sum(1 for kw in _AMBIENCE_NEG if kw in low)
            sp = sum(1 for kw in _SERVICE_POS if kw in low)
            sn = sum(1 for kw in _SERVICE_NEG if kw in low)
            cp = sum(1 for kw in _CLEANLINESS_POS if kw in low)
            cn = sum(1 for kw in _CLEANLINESS_NEG if kw in low)

            amb_pos += ap
            amb_neg += an
            srv_pos += sp
            srv_neg += sn
            cln_pos += cp
            cln_neg += cn

            if ap + sp + cp > 0:
                pos_hits.append(item.text[:220])
                chunk_ids.append(item.chunk_id)
            if an + sn + cn > 0:
                neg_hits.append(item.text[:220])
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
