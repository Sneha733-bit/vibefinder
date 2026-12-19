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
        exclude_ids = set(plan.exclude_restaurant_ids or [])

        for cand in candidates:
            if cand.restaurant_id in exclude_ids:
                continue
            if cand.best_similarity < min_similarity:
                continue
            ver = verifications_by_id.get(cand.restaurant_id)
            if ver is None or not ver.verified:
                continue
            # Mandatory location eligibility gate when a location is requested
            if plan.location and not ver.location_verified:
                continue
            # Mandatory budget, rating & cuisine eligibility gates
            if plan.max_cost is not None and (cand.cost is None or cand.cost > plan.max_cost):
                continue
            if plan.min_rating is not None and (cand.rating is None or cand.rating < plan.min_rating):
                continue
            if plan.cuisine and cand.cuisine and plan.cuisine.lower() not in cand.cuisine.lower():
                continue
            # Mandatory negative-review gate when user specifically asks for negative reviews
            if plan.review_intent == "negative" and not ver.verified_negative_evidence:
                continue
            # Mandatory occasion eligibility gate when an occasion is requested
            if plan.occasion and ver.occasion_evidence_level == "none":
                continue
            aspects = aspects_by_id.get(cand.restaurant_id)
            if not aspects:
                continue

            cleanliness_score = aspects["experience"].sub_scores.get("cleanliness")
            service_score = aspects["experience"].sub_scores.get("service")
            neg_joined = " ".join(ver.verified_negative_evidence).lower()

            # Mandatory hygiene evidence gate when user explicitly asks about hygiene/cleanliness
            if "hygiene" in plan.requested_aspects:
                if cleanliness_score is None:
                    continue
                if plan.review_intent != "negative":
                    has_hygiene_warning = any(
                        kw in neg_joined
                        for kw in (
                            "rat",
                            "rodent",
                            "cockroach",
                            "insect",
                            "dirty",
                            "unclean",
                            "hygiene",
                            "pest",
                            "stale",
                            "unhygienic",
                            "filthy",
                        )
                    )
                    if cleanliness_score < 3.5 or has_hygiene_warning:
                        continue

            # Mandatory service-complaint gate when user asks for poor service
            if plan.review_intent == "negative" and "service" in plan.requested_aspects:
                has_service_complaint = any(
                    kw in neg_joined
                    for kw in (
                        "poor service",
                        "bad service",
                        "terrible service",
                        "worst service",
                        "slow service",
                        "rude",
                        "delay",
                        "unprofessional",
                        "ignored",
                    )
                )
                if service_score is not None:
                    if service_score > 3.0 and not has_service_complaint:
                        continue
                elif not has_service_complaint:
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
            if plan.occasion:
                if ver.occasion_evidence_level == "explicit":
                    occ_note = f"Confirmed {plan.occasion} evidence."
                else:
                    occ_note = (
                        f"Indirect {plan.occasion} suitability (not confirmed "
                        f"{plan.occasion.lower()}-specific evidence)."
                    )
                explanation = f"{explanation} {occ_note}"
            evidence_combined = list(dict.fromkeys([*ver.verified_positive_evidence, *ver.verified_negative_evidence]))

            assessments = {
                "food": aspects["food"].overall_assessment,
                "experience": aspects["experience"].overall_assessment,
                "value": aspects["value"].overall_assessment,
                "verification": ver.verification_note,
            }
            if plan.review_intent == "negative":
                neg_aspects: List[str] = []
                food_score = aspects["food"].aspect_score
                if (food_score is not None and food_score <= 3.0) or any(
                    kw in neg_joined for kw in ("food", "taste", "stale", "cold", "bland", "undercooked", "overcooked", "inedible")
                ):
                    neg_aspects.append("Food")
                if (service_score is not None and service_score <= 3.0) or any(
                    kw in neg_joined
                    for kw in (
                        "poor service",
                        "bad service",
                        "terrible service",
                        "worst service",
                        "slow service",
                        "rude",
                        "delay",
                        "unprofessional",
                    )
                ):
                    neg_aspects.append("Service")
                ambience_score = aspects["experience"].sub_scores.get("ambience")
                if (ambience_score is not None and ambience_score <= 3.0) or any(
                    kw in neg_joined for kw in ("ambience", "noisy", "crowded", "cramped", "loud", "seating")
                ):
                    neg_aspects.append("Ambience")
                if (cleanliness_score is not None and cleanliness_score <= 3.0) or any(
                    kw in neg_joined for kw in ("rat", "rodent", "cockroach", "insect", "dirty", "unclean", "hygiene", "pest", "filthy")
                ):
                    neg_aspects.append("Hygiene")
                value_score = aspects["value"].aspect_score
                if (value_score is not None and value_score <= 3.0) or any(
                    kw in neg_joined for kw in ("overpriced", "expensive", "price", "cost", "value", "money")
                ):
                    neg_aspects.append("Value")
                aspect_label = ", ".join(neg_aspects) if neg_aspects else "General"
                assessments["negative_aspects"] = aspect_label
                excerpt = ver.verified_negative_evidence[0]
                explanation = (
                    f"Matches your negative-review request ({aspect_label} issues). "
                    f"Evidence sentiment: Negative. {excerpt}"
                )
            if plan.occasion:
                assessments["occasion"] = (
                    f"{plan.occasion} ({ver.occasion_evidence_level}): "
                    + (ver.occasion_evidence[0] if ver.occasion_evidence else "Indirect suitability")
                )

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
                    aspect_assessments=assessments,
                    occasion=plan.occasion,
                    occasion_evidence_level=ver.occasion_evidence_level if plan.occasion else None,
                    occasion_evidence=ver.occasion_evidence[:2] if plan.occasion else [],
                    explanation=explanation,
                    google_maps_url=build_verified_maps_url(cand.restaurant_name, cand.address, cand.location),
                )
            )

        scored.sort(
            key=lambda r: (
                len(r.negative_findings) if plan.review_intent == "negative" else 0,
                1 if r.occasion_evidence_level == "explicit" else 0,
                -r.overall_score if plan.review_intent == "negative" else r.overall_score,
                r.confidence,
            ),
            reverse=True,
        )
        selected = scored[:top_k]
        refined, llm_calls, groq_ms = self._maybe_refine_explanations_with_groq(plan, selected)
        self.last_llm_calls = llm_calls
        self.last_groq_ms = groq_ms
        return refined

    def compare_previous_results(
        self,
        query: str,
        last_recs: List[Dict[str, Any]],
        active_filters: Optional[Dict[str, Any]] = None,
        turn_type: str = "comparison",
    ) -> tuple[str, List[Dict[str, Any]]]:
        """Compare or explain previous recommendations using only verified session data."""
        if not last_recs:
            return (
                "I don't have previous restaurant recommendations in this conversation yet. "
                "Please search for restaurants first (for example, 'romantic dinner in Indiranagar'), "
                "and then ask me to compare them!",
                [],
            )

        low = (query or "").lower()
        filters = active_filters or {}

        def _fmt_scores(r: Dict[str, Any]) -> str:
            parts: List[str] = []
            if r.get("overall_score") is not None:
                parts.append(f"Overall {float(r['overall_score']):.2f}/5")
            if r.get("food_score") is not None:
                parts.append(f"Food {float(r['food_score']):.1f}/5")
            if r.get("ambience_score") is not None:
                parts.append(f"Ambience {float(r['ambience_score']):.1f}/5")
            if r.get("service_score") is not None:
                parts.append(f"Service {float(r['service_score']):.1f}/5")
            if r.get("value_score") is not None:
                parts.append(f"Value {float(r['value_score']):.1f}/5")
            if r.get("rating") is not None:
                parts.append(f"Rating {r['rating']}/5")
            if r.get("cost") is not None:
                parts.append(f"₹{r['cost']} for two")
            return ", ".join(parts)

        def _resolve_index() -> Optional[int]:
            if any(w in low for w in ("second", "2nd")):
                return min(1, len(last_recs) - 1)
            if any(w in low for w in ("third", "3rd", "last")):
                return len(last_recs) - 1
            if any(w in low for w in ("first", "1st", "this one", "this restaurant")):
                return 0
            for i, rec in enumerate(last_recs):
                name = str(rec.get("restaurant_name") or "").lower()
                if name and name in low:
                    return i
            return None

        target_idx = _resolve_index()

        # 1. Disadvantages / negatives question
        if any(w in low for w in ("disadvantage", "disadvantages", "cons", "negative", "drawback", "weakness")):
            targets = [last_recs[target_idx]] if target_idx is not None else last_recs
            lines: List[str] = []
            for r in targets:
                negs = r.get("negative_findings") or (
                    [r["negative_evidence"]] if r.get("negative_evidence") else []
                )
                if negs:
                    lines.append(f"• {r['restaurant_name']} — Caution/Negative evidence: {negs[0]}")
                else:
                    lines.append(
                        f"• {r['restaurant_name']} — No negative complaints were found in the retrieved customer reviews."
                    )
            return "\n".join(lines), targets

        # 2. Occasion suitability check (e.g. "Is the second one suitable for a birthday?" or "Which one should I choose for my birthday?")
        occ_match = re.search(
            r"\b(birthday|anniversary|date\s+night|romantic|family(?:\s+gathering|\s+dinner)?|friends(?:\s+meetup|\s+outing)?|valentine)\b",
            low,
        )
        if occ_match and ("suitable" in low or "choose for" in low or target_idx is not None):
            occ_word = occ_match.group(1).lower()
            candidates_to_check = [last_recs[target_idx]] if target_idx is not None else last_recs
            best_rec = None
            lines = []
            for r in candidates_to_check:
                ev_blob = " ".join(
                    [
                        *(r.get("occasion_evidence") or []),
                        *(r.get("positive_findings") or []),
                        str(r.get("positive_evidence") or ""),
                    ]
                ).lower()
                explicit = occ_word in ev_blob or r.get("occasion_evidence_level") == "explicit"
                if explicit:
                    if best_rec is None:
                        best_rec = r
                    lines.append(
                        f"• {r['restaurant_name']} — Verified {occ_word} evidence found ({_fmt_scores(r)}): "
                        f"{(r.get('occasion_evidence') or r.get('positive_findings') or [r.get('positive_evidence')])[0]}"
                    )
                else:
                    lines.append(
                        f"• {r['restaurant_name']} — No {occ_word}-specific review evidence in retrieved reviews "
                        f"({_fmt_scores(r)}). Positive feedback: {r.get('positive_evidence') or 'Available'}."
                    )
            if target_idx is None and best_rec is not None:
                lines.append(f"Recommendation for {occ_word}: {best_rec['restaurant_name']}.")
            return "\n".join(lines), ([best_rec] if best_rec else candidates_to_check)

        # 3. Specific single-restaurant details or "why did you recommend this restaurant?"
        if turn_type == "details" or (target_idx is not None and "better than" not in low):
            idx = target_idx if target_idx is not None else 0
            rec = last_recs[idx]
            name = rec.get("restaurant_name") or "Restaurant"
            pos = rec.get("positive_evidence") or rec.get("explanation") or "Verified customer reviews available."
            neg = rec.get("negative_evidence")
            lines = [
                f"Here are the verified details for {name}:",
                f"• Scores & Pricing: {_fmt_scores(rec)}",
                f"• Cuisine: {rec.get('cuisine') or 'Cuisine not listed'}",
                f"• Address: {rec.get('address') or rec.get('location') or 'Address unavailable'}",
                f"• Positive review evidence: {pos}",
            ]
            if neg:
                lines.append(f"• Disadvantages / Negative evidence: {neg}")
            if rec.get("confidence") is not None:
                lines.append(f"• Evidence confidence: {float(rec['confidence']):.2f}")
            if rec.get("google_maps_url"):
                lines.append(f"• Google Maps: {rec['google_maps_url']}")
            return "\n".join(lines), [rec]

        # 4. Pairwise comparison ("Is the first one better than the second?")
        if "better than" in low and len(last_recs) >= 2:
            r1, r2 = last_recs[0], last_recs[1]
            s1 = float(r1.get("overall_score") or r1.get("rating") or 0.0)
            s2 = float(r2.get("overall_score") or r2.get("rating") or 0.0)
            winner = r1 if s1 >= s2 else r2
            loser = r2 if winner is r1 else r1
            lines = [
                f"Comparing {r1['restaurant_name']} vs {r2['restaurant_name']}:",
                f"1. {r1['restaurant_name']}: {_fmt_scores(r1)}"
                + (f" | Caution: {r1['negative_evidence']}" if r1.get("negative_evidence") else ""),
                f"2. {r2['restaurant_name']}: {_fmt_scores(r2)}"
                + (f" | Caution: {r2['negative_evidence']}" if r2.get("negative_evidence") else ""),
                f"Overall, {winner['restaurant_name']} ranks higher than {loser['restaurant_name']} "
                f"based on overall score and verified review evidence.",
            ]
            return "\n".join(lines), [r1, r2]

        # 5. Cheapest
        if any(w in low for w in ("cheapest", "most affordable", "lowest price", "lowest cost")):
            priced = [r for r in last_recs if r.get("cost") is not None]
            if not priced:
                return "Cost details weren't available for those restaurants.", last_recs
            ordered = sorted(priced, key=lambda r: int(r["cost"]))
            cheapest = ordered[0]
            lines = [
                f"The cheapest option is {cheapest['restaurant_name']} at ₹{cheapest['cost']} for two ({_fmt_scores(cheapest)}).",
            ]
            for i, r in enumerate(ordered[1:], start=2):
                lines.append(f"{i}. {r['restaurant_name']}: ₹{r['cost']} for two (Rating {r.get('rating', 'N/A')}/5)")
            return "\n".join(lines), [cheapest]

        # 6. Aspect-specific comparison (ambience, food, service, value, rating)
        aspect_map = (
            (("ambience", "ambiance"), "ambience_score", "ambience"),
            (("food", "taste"), "food_score", "food"),
            (("service",), "service_score", "service"),
            (("value",), "value_score", "value"),
            (("rated", "rating"), "rating", "rating"),
        )
        for keywords, field, label in aspect_map:
            if any(k in low for k in keywords) and not any(w in low for w in ("all three", "all 3", "out of", "ranking", "compare all")):
                scored_recs = [r for r in last_recs if r.get(field) is not None]
                if not scored_recs:
                    return f"Verified {label} scores were not available for those restaurants.", last_recs
                ordered = sorted(
                    scored_recs,
                    key=lambda r: (float(r[field]), float(r.get("overall_score") or 0.0)),
                    reverse=True,
                )
                winner = ordered[0]
                lines = [
                    f"For {label}, {winner['restaurant_name']} is the strongest choice ({label.title()} {winner[field]}/5; {_fmt_scores(winner)}).",
                ]
                for i, r in enumerate(ordered[1:], start=2):
                    lines.append(f"{i}. {r['restaurant_name']} — {label.title()} {r[field]}/5 ({_fmt_scores(r)})")
                if winner.get("positive_evidence"):
                    lines.append(f"Supporting review for {winner['restaurant_name']}: {winner['positive_evidence']}")
                return "\n".join(lines), ordered

        # 7. Full ranking & comparison ("Which one is best?", "Which one is best out of 3?", "Compare all three", "Give me the ranking again")
        ranked = sorted(
            last_recs,
            key=lambda r: (
                float(r.get("overall_score") or 0.0),
                float(r.get("confidence") or 0.0),
                float(r.get("rating") or 0.0),
            ),
            reverse=True,
        )
        best = ranked[0]
        req_parts = []
        if filters.get("location"):
            req_parts.append(f"in {filters['location']}")
        if filters.get("occasion"):
            req_parts.append(f"for {filters['occasion']}")
        if filters.get("max_cost") is not None:
            req_parts.append(f"under ₹{filters['max_cost']}")
        if filters.get("requested_aspects"):
            req_parts.append(f"focused on {', '.join(filters['requested_aspects'])}")
        req_summary = f" ({' '.join(req_parts)})" if req_parts else ""

        lines = [
            f"Based on your requirements{req_summary}, {best['restaurant_name']} is the best overall choice.",
            f"1. Best overall: {best['restaurant_name']} — {_fmt_scores(best)} | Confidence: {float(best.get('confidence') or 0.0):.2f}. "
            f"Why: {best.get('positive_evidence') or best.get('explanation') or 'Strongest overall evidence.'}",
        ]
        if len(ranked) >= 2:
            second = ranked[1]
            lines.append(
                f"2. Second-best: {second['restaurant_name']} — {_fmt_scores(second)} | "
                f"{second.get('positive_evidence') or second.get('explanation') or ''}"
            )
        if len(ranked) >= 3:
            third = ranked[2]
            lines.append(
                f"3. Third-best: {third['restaurant_name']} — {_fmt_scores(third)} | "
                f"{third.get('positive_evidence') or third.get('explanation') or ''}"
            )
        neg_notes = [
            f"{r['restaurant_name']}: {r['negative_evidence']}"
            for r in ranked
            if r.get("negative_evidence")
        ]
        if neg_notes:
            lines.append("Disadvantages / Negative evidence: " + " | ".join(neg_notes))
        else:
            lines.append("Disadvantages / Negative evidence: No negative complaints were found in the retrieved reviews.")
        lines.append(f"Recommendation: I recommend {best['restaurant_name']}.")
        return "\n".join(lines), ranked
