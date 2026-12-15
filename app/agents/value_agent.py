"""Agent 5: Value Intelligence Agent — analyses cost, portion-vs-price, and budget suitability."""

from __future__ import annotations

from typing import List, Optional, Tuple

from app.models.agentic import AspectAnalysisResult, CoordinatorPlan, ExtractedRestaurantEvidence
from app.services.i18n import msg_t

_VALUE_POS: Tuple[str, ...] = (
    "value for money", "worth it", "worth the price", "worth every penny",
    "reasonable", "reasonably priced", "affordable", "pocket friendly",
    "budget friendly", "great price", "good price", "generous portion",
)
_VALUE_NEG: Tuple[str, ...] = (
    "overpriced", "too expensive", "not worth", "costly", "pricey",
    "small portion", "tiny portion", "rip off", "expensive for",
)


class ValueIntelligenceAgent:
    """Evaluates price-related review evidence, portion-vs-price, and budget suitability."""

    name = "Value Intelligence Agent"

    def analyze(
        self,
        restaurant: ExtractedRestaurantEvidence,
        plan: CoordinatorPlan,
    ) -> AspectAnalysisResult:
        pos_hits: List[str] = []
        neg_hits: List[str] = []
        chunk_ids: List[str] = []
        pos_signals = 0
        neg_signals = 0

        for item in restaurant.evidence_items:
            if item.chunk_type == "restaurant_profile":
                continue
            low = item.text.lower()
            p_count = sum(1 for kw in _VALUE_POS if kw in low)
            n_count = sum(1 for kw in _VALUE_NEG if kw in low)
            if p_count > 0:
                pos_signals += p_count
                pos_hits.append(item.text[:220])
                chunk_ids.append(item.chunk_id)
            if n_count > 0:
                neg_signals += n_count
                neg_hits.append(item.text[:220])
                chunk_ids.append(item.chunk_id)

        budget_notes: List[str] = []
        budget_score_adj = 0.0
        has_budget_check = restaurant.cost is not None and plan.max_cost is not None
        if has_budget_check:
            if restaurant.cost <= plan.max_cost:
                budget_notes.append(f"₹{restaurant.cost} for two fits within your ₹{plan.max_cost} budget.")
                budget_score_adj = 0.35
            else:
                budget_notes.append(f"₹{restaurant.cost} for two exceeds your ₹{plan.max_cost} budget.")
                budget_score_adj = -0.8

        lang = plan.language
        total_review_signals = pos_signals + neg_signals
        if total_review_signals == 0 and restaurant.cost is None:
            return AspectAnalysisResult(
                restaurant_id=restaurant.restaurant_id,
                agent_name=self.name,
                aspect_score=None,
                positive_evidence=[],
                negative_evidence=[],
                overall_assessment=msg_t(lang, "insufficient_evidence"),
                confidence=0.0,
                has_sufficient_evidence=False,
                source_chunk_ids=[],
            )

        if total_review_signals > 0:
            base = 1.5 + 3.3 * (pos_signals / total_review_signals)
            score = round(min(5.0, max(1.0, base + budget_score_adj)), 2)
            confidence = round(min(1.0, 0.4 + 0.15 * len(set(chunk_ids))), 2)
        else:
            # Cost metadata alone without review-level value commentary
            score = round(4.0 if (has_budget_check and restaurant.cost <= plan.max_cost) else 3.4, 2)
            confidence = 0.35 if has_budget_check else 0.25

        if total_review_signals > 0 and neg_signals == 0:
            assessment = msg_t(lang, "val_pos")
        elif neg_signals > pos_signals:
            assessment = msg_t(lang, "val_neg")
        elif restaurant.cost is not None:
            assessment = msg_t(lang, "val_cost", cost=restaurant.cost)
        else:
            assessment = msg_t(lang, "insufficient_evidence")

        if budget_notes:
            assessment = f"{assessment} {budget_notes[0]}".strip()

        return AspectAnalysisResult(
            restaurant_id=restaurant.restaurant_id,
            agent_name=self.name,
            aspect_score=score,
            positive_evidence=list(dict.fromkeys(pos_hits))[:2],
            negative_evidence=list(dict.fromkeys(neg_hits))[:2],
            overall_assessment=assessment,
            confidence=confidence,
            has_sufficient_evidence=True,
            source_chunk_ids=list(dict.fromkeys(chunk_ids)),
        )
