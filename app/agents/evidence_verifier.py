"""Agent 6: Evidence Verification Agent — verifies grounding, detects contradictions and duplicates."""

from __future__ import annotations

import re
from typing import Dict, List

from app.models.agentic import (
    AspectAnalysisResult,
    ExtractedRestaurantEvidence,
    VerifiedRestaurantEvidence,
)


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


class EvidenceVerificationAgent:
    """Verifies every aspect claim against retrieved restaurant chunks and calculates confidence."""

    name = "Evidence Verification Agent"

    def verify(
        self,
        restaurant: ExtractedRestaurantEvidence,
        aspect_results: Dict[str, AspectAnalysisResult],
    ) -> VerifiedRestaurantEvidence:
        chunk_map = {item.chunk_id: item for item in restaurant.evidence_items}
        review_texts = [
            _norm(item.text)
            for item in restaurant.evidence_items
            if item.chunk_type != "restaurant_profile"
        ]

        verified_pos: List[str] = []
        verified_neg: List[str] = []
        verified_chunk_ids: set[str] = set()
        rejected_claims: List[str] = []
        seen_evidence_norms: set[str] = set()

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
                if sn_norm in seen_evidence_norms:
                    continue
                if any(sn_norm[:40] in rt for rt in review_texts):
                    seen_evidence_norms.add(sn_norm)
                    verified_pos.append(snippet)
                else:
                    rejected_claims.append(f"Rejected ungrounded positive claim from {agent_key}.")

            for snippet in res.negative_evidence:
                sn_norm = _norm(snippet)
                if not sn_norm:
                    continue
                if sn_norm in seen_evidence_norms:
                    continue
                if any(sn_norm[:40] in rt for rt in review_texts):
                    seen_evidence_norms.add(sn_norm)
                    verified_neg.append(snippet)
                else:
                    rejected_claims.append(f"Rejected ungrounded negative claim from {agent_key}.")

        # Fallback: include top verified review chunk if aspects had sparse keyword hits
        if not verified_pos and not verified_neg:
            for item in restaurant.evidence_items:
                if item.chunk_type != "restaurant_profile":
                    verified_chunk_ids.add(item.chunk_id)
                    bucket = (item.sentiment_bucket or "").lower()
                    if "negative" in bucket:
                        verified_neg.append(item.text[:220])
                    else:
                        verified_pos.append(item.text[:220])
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
                verification_note="Insufficient evidence: no verified customer review excerpts retrieved.",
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
            verification_note=(
                "Evidence verified with conflicting review signals."
                if has_contradictions
                else "Evidence verified against retrieved restaurant reviews."
            ),
        )
