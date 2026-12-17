"""Agent 7: Decision and Ranking Agent — scores, ranks, rejects unsupported candidates, and explains."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

from app.config import Settings, get_settings
from app.models.agentic import (
    AgenticRestaurantResult,
    AspectAnalysisResult,
    CoordinatorPlan,
    ExtractedRestaurantEvidence,
    VerifiedRestaurantEvidence,
)
from app.services.guardrails import sanitize_user_facing_text
from app.services.i18n import get_language_name, msg_t

logger = logging.getLogger(__name__)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)


def build_verified_maps_url(name: str, address: Optional[str], location: Optional[str]) -> Optional[str]:
    verified_loc = (address or "").strip() or (location or "").strip()
    if not verified_loc:
        return None
    query = ", ".join(p for p in (name.strip(), verified_loc) if p)
    return f"https://www.google.com/maps/search/?{urlencode({'api': '1', 'query': query})}"


class DecisionAndRankingAgent:
    """Ranks verified restaurants using configurable aspect weights and evidence quality."""

    name = "Decision and Ranking Agent"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._groq_client = None

    def _get_groq_client(self):
        if self._groq_client is None:
            from groq import Groq

            api_key = self.settings.GROQ_API_KEY.get_secret_value() if self.settings.GROQ_API_KEY else ""
            self._groq_client = Groq(
                api_key=api_key,
                timeout=min(self.settings.GROQ_TIMEOUT_SECONDS, 4.5),
                max_retries=0,
            )
        return self._groq_client

    def _compute_weighted_score(
        self,
        restaurant: ExtractedRestaurantEvidence,
        aspects: Dict[str, AspectAnalysisResult],
        verification: VerifiedRestaurantEvidence,
        weights: Dict[str, float],
    ) -> float:
        food_score = aspects["food"].aspect_score
        ambience_score = aspects["experience"].sub_scores.get("ambience")
        service_score = aspects["experience"].sub_scores.get("service")
        value_score = aspects["value"].aspect_score
        relevance_score = round(min(5.0, max(1.0, restaurant.best_similarity * 5.0)), 2)

        available_terms: List[Tuple[float, float]] = [
            (relevance_score, weights.get("relevance", 0.15))
        ]
        for sc, key in (
            (food_score, "food"),
            (ambience_score, "ambience"),
            (service_score, "service"),
            (value_score, "value"),
        ):
            if sc is not None:
                available_terms.append((sc, weights.get(key, 0.2)))

        weight_sum = sum(w for _, w in available_terms) or 1.0
        raw_weighted = sum(sc * w for sc, w in available_terms) / weight_sum
        # Penalize sparse evidence coverage without treating missing evidence as positive
        coverage_multiplier = 0.78 + 0.22 * verification.evidence_coverage
        return round(min(5.0, raw_weighted * coverage_multiplier), 2)

    def _deterministic_explanation(
        self,
        restaurant: ExtractedRestaurantEvidence,
        aspects: Dict[str, AspectAnalysisResult],
        verification: VerifiedRestaurantEvidence,
        overall_score: float,
        language: str = "en",
    ) -> str:
        highlights: List[str] = []
        if aspects["food"].aspect_score is not None:
            highlights.append(f"Food {aspects['food'].aspect_score}/5")
        amb = aspects["experience"].sub_scores.get("ambience")
        srv = aspects["experience"].sub_scores.get("service")
        if amb is not None:
            highlights.append(f"Ambience {amb}/5")
        if srv is not None:
            highlights.append(f"Service {srv}/5")
        if aspects["value"].aspect_score is not None:
            highlights.append(f"Value {aspects['value'].aspect_score}/5")

        aspect_txt = ", ".join(highlights) if highlights else "Verified review relevance"
        base = msg_t(
            language,
            "rank_summary",
            score=overall_score,
            highlights=aspect_txt,
            conf=verification.confidence,
        )
        if verification.has_contradictions:
            return base + msg_t(language, "rank_conflict_note")
        return base

    def _maybe_refine_explanations_with_groq(
        self,
        plan: CoordinatorPlan,
        ranked: List[AgenticRestaurantResult],
    ) -> tuple[List[AgenticRestaurantResult], int, float]:
        """Optionally generate concise natural-language explanations via Groq when needed."""
        if not ranked or not self.settings.is_groq_configured:
            return ranked, 0, 0.0
        # Deterministic explanations are already localized and grounded; only invoke Groq
        # when comparison synthesis is requested.
        if not plan.is_comparison_query:
            return ranked, 0, 0.0

        import time
        t0 = time.perf_counter()
        try:
            client = self._get_groq_client()
            compact_input = [
                {
                    "restaurant_id": r.restaurant_id,
                    "name": r.name,
                    "food_score": r.food_score,
                    "ambience_score": r.ambience_score,
                    "service_score": r.service_score,
                    "value_score": r.value_score,
                    "confidence": r.confidence,
                    "positive_findings": r.positive_findings[:1],
                    "negative_findings": r.negative_findings[:1],
                }
                for r in ranked
            ]
            lang_name = get_language_name(plan.language)
            completion = client.chat.completions.create(
                model=self.settings.GROQ_MODEL,
                temperature=0.2,
                max_tokens=1200,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"Respond strictly in {lang_name} (language code: {plan.language}). "
                            "Write 1 concise sentence per restaurant explaining its ranking strictly using "
                            "the provided scores and findings. Preserve restaurant names, addresses, and cuisine names "
                            "in their original form, and never invent facts, ratings, prices, or IDs. "
                            'Return JSON: {"explanations": {"<restaurant_id>": "sentence"}}'
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"query": plan.user_query, "restaurants": compact_input},
                            ensure_ascii=False,
                        ),
                    },
                ],
            )
            raw = completion.choices[0].message.content or ""
            cleaned_json = _CODE_FENCE_RE.sub("", raw.strip()).strip()
            parsed: Dict[str, Any] = json.loads(cleaned_json)
            explanations = parsed.get("explanations") or {}
            if isinstance(explanations, dict):
                for item in ranked:
                    custom = explanations.get(item.restaurant_id)
                    if isinstance(custom, str) and custom.strip():
                        safe = sanitize_user_facing_text(custom)
                        if safe:
                            item.explanation = safe[:260]
        except Exception as exc:
            logger.warning("Groq explanation synthesis skipped; using deterministic explanations: %s", exc)
        return ranked, 1, round((time.perf_counter() - t0) * 1000, 2)

    def decide(
        self,
        plan: CoordinatorPlan,
        candidates: List[ExtractedRestaurantEvidence],
        aspects_by_id: Dict[str, Dict[str, AspectAnalysisResult]],
        verifications_by_id: Dict[str, VerifiedRestaurantEvidence],
        top_k: int = 3,
        min_similarity: float = 0.35,
    ) -> List[AgenticRestaurantResult]:
        scored: List[AgenticRestaurantResult] = []

        for cand in candidates:
            if cand.best_similarity < min_similarity:
                continue
            ver = verifications_by_id.get(cand.restaurant_id)
            if ver is None or not ver.verified:
                continue
            aspects = aspects_by_id.get(cand.restaurant_id)
            if not aspects:
                continue

            overall_score = self._compute_weighted_score(
                restaurant=cand,
                aspects=aspects,
                verification=ver,
                weights=plan.scoring_weights,
            )
            explanation = self._deterministic_explanation(
                cand, aspects, ver, overall_score, language=plan.language
            )
            evidence_combined = list(dict.fromkeys([*ver.verified_positive_evidence, *ver.verified_negative_evidence]))

            scored.append(
                AgenticRestaurantResult(
                    restaurant_id=cand.restaurant_id,
                    name=cand.restaurant_name,
                    rating=cand.rating,
                    cost=cand.cost,
                    cuisine=cand.cuisine,
                    location=cand.location,
                    address=cand.address,
                    listed_in_city=cand.listed_in_city,
                    food_score=aspects["food"].aspect_score,
                    ambience_score=aspects["experience"].sub_scores.get("ambience"),
                    service_score=aspects["experience"].sub_scores.get("service"),
                    value_score=aspects["value"].aspect_score,
                    overall_score=overall_score,
                    confidence=ver.confidence,
                    evidence=evidence_combined[:4],
                    positive_findings=ver.verified_positive_evidence[:3],
                    negative_findings=ver.verified_negative_evidence[:2],
                    aspect_assessments={
                        "food": aspects["food"].overall_assessment,
                        "experience": aspects["experience"].overall_assessment,
                        "value": aspects["value"].overall_assessment,
                        "verification": ver.verification_note,
                    },
                    explanation=explanation,
                    google_maps_url=build_verified_maps_url(cand.restaurant_name, cand.address, cand.location),
                )
            )

        scored.sort(key=lambda r: (r.overall_score, r.confidence), reverse=True)
        selected = scored[:top_k]
        refined, llm_calls, groq_ms = self._maybe_refine_explanations_with_groq(plan, selected)
        self.last_llm_calls = llm_calls
        self.last_groq_ms = groq_ms
        return refined
