"""Agent 6: Evidence Verification Agent — verifies grounding, detects contradictions and duplicates."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from app.models.agentic import (
    AspectAnalysisResult,
    ExtractedRestaurantEvidence,
    VerifiedRestaurantEvidence,
)
from app.services.i18n import msg_t
from app.services.location_intelligence import matches_requested_location
from app.services.occasion_intelligence import evaluate_occasion_evidence
from app.services.sentiment_intelligence import analyze_review_sentiment, safe_preserve_review_snippet


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


class EvidenceVerificationAgent:
    """Verifies every aspect claim against retrieved restaurant chunks and calculates confidence."""

    name = "Evidence Verification Agent"

    def verify(
        self,
        restaurant: ExtractedRestaurantEvidence,
        aspect_results: Dict[str, AspectAnalysisResult],
        language: str = "en",
        occasion: Optional[str] = None,
        requested_location: Optional[str] = None,
    ) -> VerifiedRestaurantEvidence:
        chunk_map = {item.chunk_id: item for item in restaurant.evidence_items}
        raw_review_texts = [
            item.text
            for item in restaurant.evidence_items
            if item.chunk_type != "restaurant_profile"
        ]
        review_texts = [_norm(t) for t in raw_review_texts]
        occ_assessment = evaluate_occasion_evidence(occasion, raw_review_texts)
        loc_verified = matches_requested_location(
            requested_location,
            location=restaurant.location,
            address=restaurant.address,
            listed_in_city=restaurant.listed_in_city,
        )

        verified_pos: List[str] = []
        verified_neg: List[str] = []
        verified_chunk_ids: set[str] = set()
        rejected_claims: List[str] = []
        seen_pos_norms: set[str] = set()
        seen_neg_norms: set[str] = set()

        for agent_key, res in aspect_results.items():
            if res.restaurant_id != restaurant.restaurant_id:
                rejected_claims.append(
                    f"Rejected {agent_key} result belonging to wrong restaurant '{res.restaurant_id}'."
                )
                continue

            for cid in res.source_chunk_ids:
                if cid in chunk_map:
                    verified_chunk_ids.add(cid)
                else:
                    rejected_claims.append(
                        f"Rejected unsupported chunk reference from {agent_key}."
                    )

            for snippet in res.positive_evidence:
                sn_norm = _norm(snippet)
                if not sn_norm:
                    continue
                if sn_norm in seen_pos_norms:
                    continue
                if analyze_review_sentiment(snippet).has_hygiene_warning:
                    rejected_claims.append(f"Rejected hygiene warning placed in positive_evidence from {agent_key}.")
                    continue
                if any(sn_norm[:40] in rt for rt in review_texts):
                    seen_pos_norms.add(sn_norm)
                    verified_pos.append(snippet)
                else:
                    rejected_claims.append(f"Rejected ungrounded positive claim from {agent_key}.")

            for snippet in res.negative_evidence:
                sn_norm = _norm(snippet)
                if not sn_norm:
                    continue
                if sn_norm in seen_neg_norms:
                    continue
                if any(sn_norm[:40] in rt for rt in review_texts):
                    seen_neg_norms.add(sn_norm)
                    verified_neg.append(snippet)
                else:
                    rejected_claims.append(f"Rejected ungrounded negative claim from {agent_key}.")

        # Fallback: include top verified review chunk using context-aware sentiment (never bucket alone)
        if not verified_pos and not verified_neg:
            for item in restaurant.evidence_items:
                if item.chunk_type != "restaurant_profile":
                    verified_chunk_ids.add(item.chunk_id)
                    sent = analyze_review_sentiment(item.text)
                    snippet = safe_preserve_review_snippet(item.text, 240)
                    if sent.overall == "Negative":
                        verified_neg.append(snippet)
                    elif sent.overall in ("Positive", "Mixed"):
                        verified_pos.append(snippet)
                    if len(verified_pos) + len(verified_neg) >= 2:
                        break

        missing_fields: List[str] = []
        if restaurant.rating is None:
            missing_fields.append("rating")
        if restaurant.cost is None:
            missing_fields.append("cost")
        if not restaurant.address and not restaurant.location:
            missing_fields.append("address")
        if not review_texts:
            missing_fields.append("customer_reviews")

        has_contradictions = bool(verified_pos and verified_neg)
        contradiction_summary = (
            "Contradictory customer opinions detected across positive and negative review evidence."
            if has_contradictions
            else None
        )

        sufficient_aspects = sum(1 for res in aspect_results.values() if res.has_sufficient_evidence)
        coverage = round(sufficient_aspects / max(1, len(aspect_results)), 2)
        consistency = 0.72 if has_contradictions else (1.0 if verified_chunk_ids else 0.0)

        if not verified_chunk_ids and not review_texts:
            return VerifiedRestaurantEvidence(
                restaurant_id=restaurant.restaurant_id,
                restaurant_name=restaurant.restaurant_name,
                verified=False,
                confidence=0.0,
                evidence_coverage=0.0,
                evidence_consistency=0.0,
                has_contradictions=False,
                rejected_claims=rejected_claims,
                missing_fields=missing_fields,
                occasion=occ_assessment.occasion,
                occasion_evidence_level=occ_assessment.evidence_level,
                occasion_confidence=occ_assessment.confidence,
                occasion_evidence=occ_assessment.supporting_snippets,
                location_verified=loc_verified,
                verification_note=msg_t(language, "ver_none"),
            )

        chunk_factor = min(1.0, 0.35 + 0.15 * len(verified_chunk_ids))
        confidence = round(min(1.0, (0.45 * chunk_factor) + (0.35 * coverage) + (0.20 * consistency)), 2)

        return VerifiedRestaurantEvidence(
            restaurant_id=restaurant.restaurant_id,
            restaurant_name=restaurant.restaurant_name,
            verified=True,
            confidence=confidence,
            evidence_coverage=coverage,
            evidence_consistency=consistency,
            has_contradictions=has_contradictions,
            contradiction_summary=contradiction_summary,
            rejected_claims=rejected_claims,
            missing_fields=missing_fields,
            verified_positive_evidence=verified_pos[:3],
            verified_negative_evidence=verified_neg[:2],
            verified_chunk_ids=sorted(verified_chunk_ids),
            occasion=occ_assessment.occasion,
            occasion_evidence_level=occ_assessment.evidence_level,
            occasion_confidence=occ_assessment.confidence,
            occasion_evidence=occ_assessment.supporting_snippets,
            location_verified=loc_verified,
            verification_note=(
                msg_t(language, "ver_conflict")
                if has_contradictions
                else msg_t(language, "ver_ok")
            ),
        )
