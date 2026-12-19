"""Agent 3: Food Intelligence Agent — analyses taste, quality, freshness, variety, portions, consistency."""

from __future__ import annotations

from typing import List, Tuple

from app.models.agentic import AspectAnalysisResult, ExtractedRestaurantEvidence
from app.services.i18n import msg_t
from app.services.sentiment_intelligence import analyze_review_sentiment, safe_preserve_review_snippet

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

    def analyze(self, restaurant: ExtractedRestaurantEvidence, language: str = "en") -> AspectAnalysisResult:
        pos_hits: List[str] = []
        neg_hits: List[str] = []
        chunk_ids: List[str] = []
        pos_signals = 0
        neg_signals = 0

        for item in restaurant.evidence_items:
            if item.chunk_type == "restaurant_profile":
                continue
            sent = analyze_review_sentiment(item.text)
            food_sent = sent.aspects.food or sent.overall
            low = item.text.lower()
            p_count = sum(1 for kw in _FOOD_POS if kw in low)
            n_count = sum(1 for kw in _FOOD_NEG if kw in low)
            mentions_food = any(w in low for w in ("food", "dish", "biryani", "pizza", "pasta", "curry", "taste", "menu", "portion", "quality", "chinese", "noodles"))

            if food_sent in ("Positive", "Mixed") and (p_count > 0 or mentions_food):
                pos_signals += max(1, p_count)
                pos_text = " ".join(sent.positive_clauses) if (sent.overall == "Mixed" and sent.positive_clauses) else item.text
                if not analyze_review_sentiment(pos_text).has_hygiene_warning:
                    pos_hits.append(safe_preserve_review_snippet(pos_text, 240))
                chunk_ids.append(item.chunk_id)
            if (food_sent in ("Negative", "Mixed") and (n_count > 0 or sent.negative_signals > 0) and mentions_food) or sent.has_hygiene_warning:
                neg_signals += max(1, n_count)
                neg_text = (
                    " ".join(sent.hygiene_warning_clauses or sent.negative_clauses)
                    if (sent.overall == "Mixed" and (sent.hygiene_warning_clauses or sent.negative_clauses))
                    else item.text
                )
                neg_hits.append(safe_preserve_review_snippet(neg_text, 240))
                chunk_ids.append(item.chunk_id)

        total_signals = pos_signals + neg_signals
        if total_signals == 0:
            return AspectAnalysisResult(
                restaurant_id=restaurant.restaurant_id,
                agent_name=self.name,
                aspect_score=None,
                positive_evidence=[],
                negative_evidence=[],
                overall_assessment=msg_t(language, "insufficient_evidence"),
                confidence=0.0,
                has_sufficient_evidence=False,
                source_chunk_ids=[],
            )

        ratio = pos_signals / total_signals
        score = round(1.5 + 3.4 * ratio, 2)
        confidence = round(min(1.0, 0.35 + 0.15 * len(set(chunk_ids))), 2)

        if neg_signals == 0:
            assessment = msg_t(language, "food_pos")
        elif pos_signals > neg_signals:
            assessment = msg_t(language, "food_mixed")
        else:
            assessment = msg_t(language, "food_neg")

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
