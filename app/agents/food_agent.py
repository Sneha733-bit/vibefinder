"""Agent 3: Food Intelligence Agent — analyses taste, quality, freshness, variety, portions, consistency."""

from __future__ import annotations

from typing import List, Tuple

from app.models.agentic import AspectAnalysisResult, ExtractedRestaurantEvidence

_FOOD_POS: Tuple[str, ...] = (
    "delicious", "tasty", "flavorful", "flavourful", "fresh", "authentic",
    "amazing food", "good food", "great food", "yummy", "crispy", "hot",
    "generous portion", "good portion", "variety", "extensive menu", "consistent",
    "mouthwatering", "scrumptious", "well cooked", "loved the food",
)

_FOOD_NEG: Tuple[str, ...] = (
    "bland", "tasteless", "stale", "cold food", "undercooked", "overcooked",
    "soggy", "small portion", "tiny portion", "oily", "too salty", "bad food",
    "average food", "disappointing food", "limited menu", "inconsistent",
    "not fresh", "burnt", "raw",
)


class FoodIntelligenceAgent:
    """Evaluates food quality, taste, freshness, variety, portion size, and consistency."""

    name = "Food Intelligence Agent"

    def analyze(self, restaurant: ExtractedRestaurantEvidence) -> AspectAnalysisResult:
        pos_hits: List[str] = []
        neg_hits: List[str] = []
        chunk_ids: List[str] = []
        pos_signals = 0
        neg_signals = 0

        for item in restaurant.evidence_items:
            if item.chunk_type == "restaurant_profile":
                continue
            low = item.text.lower()
            p_count = sum(1 for kw in _FOOD_POS if kw in low)
            n_count = sum(1 for kw in _FOOD_NEG if kw in low)
            bucket = (item.sentiment_bucket or "").lower()

            if p_count > 0 or (n_count == 0 and "positive" in bucket and any(w in low for w in ("food", "dish", "biryani", "pizza", "pasta", "curry", "taste", "menu"))):
                pos_signals += max(1, p_count)
                pos_hits.append(item.text[:220])
                chunk_ids.append(item.chunk_id)
            if n_count > 0 or (p_count == 0 and "negative" in bucket and any(w in low for w in ("food", "dish", "taste", "portion", "quality"))):
                neg_signals += max(1, n_count)
                neg_hits.append(item.text[:220])
                chunk_ids.append(item.chunk_id)

        total_signals = pos_signals + neg_signals
        if total_signals == 0:
            return AspectAnalysisResult(
                restaurant_id=restaurant.restaurant_id,
                agent_name=self.name,
                aspect_score=None,
                positive_evidence=[],
                negative_evidence=[],
                overall_assessment="Insufficient evidence",
                confidence=0.0,
                has_sufficient_evidence=False,
                source_chunk_ids=[],
            )

        ratio = pos_signals / total_signals
        score = round(1.5 + 3.4 * ratio, 2)
        confidence = round(min(1.0, 0.35 + 0.15 * len(set(chunk_ids))), 2)

        if neg_signals == 0:
            assessment = "Customer reviews consistently praise food taste, freshness, and quality."
        elif pos_signals > neg_signals:
            assessment = "Mostly positive food feedback with minor quality or portion cautions."
        else:
            assessment = "Mixed to negative food feedback reported in customer reviews."

        return AspectAnalysisResult(
            restaurant_id=restaurant.restaurant_id,
            agent_name=self.name,
            aspect_score=min(5.0, max(1.0, score)),
            positive_evidence=list(dict.fromkeys(pos_hits))[:2],
            negative_evidence=list(dict.fromkeys(neg_hits))[:2],
            overall_assessment=assessment,
            confidence=confidence,
            has_sufficient_evidence=True,
            source_chunk_ids=list(dict.fromkeys(chunk_ids)),
        )
