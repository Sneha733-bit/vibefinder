"""Central Multi-Agent Orchestrator coordinating all 7 VibeFinder agents."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Dict, List, Optional

from app.agents.coordinator import CoordinatorAgent
from app.agents.decision_agent import DecisionAndRankingAgent, build_verified_maps_url
from app.agents.evidence_verifier import EvidenceVerificationAgent
from app.agents.experience_agent import ExperienceIntelligenceAgent
from app.agents.food_agent import FoodIntelligenceAgent
from app.agents.review_extractor import ReviewExtractionAgent
from app.agents.value_agent import ValueIntelligenceAgent
from app.config import Settings, get_settings
from app.models.agentic import (
    AgenticRecommendRequest,
    AgenticRecommendResponse,
    AspectAnalysisResult,
    CoordinatorPlan,
    ExecutionStepState,
    ExtractedRestaurantEvidence,
    ReviewExtractionResult,
    VerifiedRestaurantEvidence,
)
from app.services.cache import BoundedTTLCache, build_cache_key
from app.services.guardrails import fix_mojibake
from app.services.i18n import build_out_of_domain_reply, msg_t
from app.services.retrieval_service import CollectionNotFoundError, SemanticRetriever

logger = logging.getLogger(__name__)


def enrich_agentic_locations_from_sqlite(
    response: AgenticRecommendResponse,
    db_path: Path,
) -> AgenticRecommendResponse:
    """Enrich agentic restaurant results with verified SQLite address/city in read-only mode."""
    if not response.restaurants or not db_path.exists():
        return response

    target_ids = {r.restaurant_id for r in response.restaurants}
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        try:
            placeholders = ",".join("?" for _ in target_ids)
            rows = conn.execute(
                f"SELECT restaurant_id, address, location, listed_in_city FROM restaurants WHERE restaurant_id IN ({placeholders})",
                tuple(target_ids),
            ).fetchall()
            loc_map = {
                str(r[0]): {"address": r[1], "location": r[2], "listed_in_city": r[3]}
                for r in rows
            }
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("SQLite location enrichment failed in agentic mode: %s", exc)
        return response

    for item in response.restaurants:
        info = loc_map.get(item.restaurant_id)
        if not info:
            continue
        if not item.address and info["address"]:
            item.address = fix_mojibake(info["address"])
        if not item.location and info["location"]:
            item.location = fix_mojibake(info["location"])
        if not item.listed_in_city and info["listed_in_city"]:
            item.listed_in_city = fix_mojibake(info["listed_in_city"])
        item.google_maps_url = build_verified_maps_url(item.name, item.address, item.location)

    return response


def _enrich_extracted_candidates_from_sqlite(
    candidates: List[ExtractedRestaurantEvidence],
    db_path: Path,
) -> None:
    """Populate verified SQLite address/location/city onto extracted candidates before verification."""
    if not candidates or not db_path.exists():
        return
    target_ids = {c.restaurant_id for c in candidates}
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        try:
            placeholders = ",".join("?" for _ in target_ids)
            rows = conn.execute(
                f"SELECT restaurant_id, address, location, listed_in_city FROM restaurants WHERE restaurant_id IN ({placeholders})",
                tuple(target_ids),
            ).fetchall()
            loc_map = {
                str(r[0]): {"address": r[1], "location": r[2], "listed_in_city": r[3]}
                for r in rows
            }
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("SQLite candidate enrichment failed: %s", exc)
        return

    for c in candidates:
        info = loc_map.get(c.restaurant_id)
        if not info:
            continue
        if not c.address and info["address"]:
            c.address = fix_mojibake(info["address"])
        if not c.location and info["location"]:
            c.location = fix_mojibake(info["location"])
        if not c.listed_in_city and info["listed_in_city"]:
            c.listed_in_city = fix_mojibake(info["listed_in_city"])


def _build_no_match_message(plan: CoordinatorPlan, candidates_count: int = 0) -> str:
    """Return a distinct, honest no-match explanation based on failure reason."""
    if plan.location:
        if candidates_count > 0:
            if "hygiene" in plan.requested_aspects:
                return (
                    f"Hygiene and cleanliness could not be verified from available customer reviews "
                    f"for restaurants in {plan.location}."
                )
            if plan.review_intent == "negative":
                return (
                    f"No genuine negative review evidence was found for the retrieved restaurants "
                    f"in {plan.location}."
                )
            if plan.max_cost is not None:
                return (
                    f"No restaurants in {plan.location} matched your budget limit of "
                    f"₹{plan.max_cost} for two with verified review evidence."
                )
            if plan.occasion:
                return (
                    f"No restaurants in {plan.location} had verified {plan.occasion.lower()} "
                    f"review evidence in our current dataset."
                )
        return (
            f"I couldn't find restaurants in {plan.location} in our current dataset. "
            "I don't want to recommend restaurants from a different city. Please try a supported location."
        )
    if "hygiene" in plan.requested_aspects:
        return "Hygiene and cleanliness could not be verified from available customer reviews."
    if plan.review_intent == "negative":
        return "No genuine negative review evidence was found for the retrieved restaurants."
    if plan.max_cost is not None:
        return f"No restaurants matched your budget limit of ₹{plan.max_cost} for two with verified review evidence."
    if plan.occasion:
        return f"No restaurants had verified {plan.occasion.lower()} review evidence in our current dataset."
    return msg_t(plan.language, "no_matches")


class AgentOrchestrator:
    """Executes the 7-agent review intelligence pipeline with timeouts, retries, and concurrency."""

    def __init__(
        self,
        retriever: SemanticRetriever,
        settings: Optional[Settings] = None,
        sqlite_db_path: Path = Path("data/processed/vibefinder.db"),
        agent_timeout_seconds: float = 8.0,
        max_retries: int = 1,
    ) -> None:
        self.settings = settings or get_settings()
        self.sqlite_db_path = sqlite_db_path
        self.agent_timeout_seconds = agent_timeout_seconds
        self.max_retries = max_retries

        self.coordinator = CoordinatorAgent()
        self.review_extractor = ReviewExtractionAgent(retriever=retriever)
        self.food_agent = FoodIntelligenceAgent()
        self.experience_agent = ExperienceIntelligenceAgent()
        self.value_agent = ValueIntelligenceAgent()
        self.evidence_verifier = EvidenceVerificationAgent()
        self.decision_agent = DecisionAndRankingAgent(settings=self.settings)
        self._response_cache = BoundedTTLCache(max_entries=128, ttl_seconds=180.0)
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="vibefinder_agent")

    def _run_with_retry(self, fn: Callable[[], Any]) -> Any:
        last_exc: Optional[Exception] = None
        for _ in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
        raise last_exc  # type: ignore[misc]

    def _safe_aspect_fallback(self, restaurant_id: str, agent_name: str, reason: str) -> AspectAnalysisResult:
        return AspectAnalysisResult(
            restaurant_id=restaurant_id,
            agent_name=agent_name,
            aspect_score=None,
            positive_evidence=[],
            negative_evidence=[],
            overall_assessment=f"Insufficient evidence ({reason})",
            confidence=0.0,
            has_sufficient_evidence=False,
            source_chunk_ids=[],
        )

    def run(self, request: AgenticRecommendRequest) -> AgenticRecommendResponse:
        pipeline_t0 = time.perf_counter()
        steps: List[ExecutionStepState] = []

        # Step 1: Coordinator Agent
        t0 = time.perf_counter()
        plan: CoordinatorPlan = self.coordinator.create_plan(
            query=request.query,
            occasion=request.occasion,
            filters=request.filters,
            priorities=request.priorities,
            language=request.language,
            settings=self.settings,
            conversation_context=request.conversation_context,
        )
        if request.exclude_restaurant_ids:
            merged_excl = list(dict.fromkeys([*plan.exclude_restaurant_ids, *request.exclude_restaurant_ids]))
            plan.exclude_restaurant_ids = merged_excl
        if plan.min_rating is None and request.min_rating is not None:
            plan.min_rating = request.min_rating
        effective_top_k = plan.top_k_override or request.top_k
        steps.append(
            ExecutionStepState(
                step_id="coordinator",
                agent_name=self.coordinator.name,
                label="Understanding user requirements",
                status="completed",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=(
                    "Greeting detected"
                    if plan.is_greeting
                    else ("Out-of-domain query detected" if plan.is_out_of_domain else "Execution plan created")
                ),
            )
        )

        if plan.is_greeting:
            return AgenticRecommendResponse(
                status="greeting",
                language=plan.language,
                message=plan.greeting_reply,
                restaurants=[],
                agent_summary={"coordinator": "Greeting handled without retrieval"},
                execution_metadata={"total_duration_ms": round((time.perf_counter() - pipeline_t0) * 1000, 2)},
                steps=steps,
            )

        if plan.is_lodging_only:
            return AgenticRecommendResponse(
                status="out_of_domain",
                language=plan.language,
                message=(
                    "VibeFinder searches restaurant and dining experiences only; "
                    "our dataset does not include lodging or hotel room stays."
                ),
                restaurants=[],
                agent_summary={"coordinator": "Lodging-only hotel query limitation explained"},
                execution_metadata={"total_duration_ms": round((time.perf_counter() - pipeline_t0) * 1000, 2)},
                steps=steps,
            )

        if plan.is_out_of_domain:
            return AgenticRecommendResponse(
                status="out_of_domain",
                language=plan.language,
                message=build_out_of_domain_reply(plan.user_query, plan.language),
                restaurants=[],
                agent_summary={"coordinator": "Out-of-domain redirect"},
                execution_metadata={"total_duration_ms": round((time.perf_counter() - pipeline_t0) * 1000, 2)},
                steps=steps,
            )

        cache_key = build_cache_key(
            "agentic",
            (plan.retrieval_query or request.query or "").strip().lower(),
            (plan.occasion or request.occasion or "").strip().lower() or None,
            plan.location,
            plan.cuisine,
            plan.max_cost,
            plan.min_rating,
            tuple(plan.requested_aspects),
            tuple(sorted(plan.exclude_restaurant_ids)),
            effective_top_k,
            request.priorities,
            plan.language,
        )
        cached_resp = self._response_cache.get(cache_key)
        if cached_resp is not None:
            total_ms = round((time.perf_counter() - pipeline_t0) * 1000, 2)
            logger.info(
                "agentic_pipeline_timing status=%s total_ms=%.2f cache_hit=True llm_calls=0 groq_ms=0.00 lang=%s",
                cached_resp.status,
                total_ms,
                plan.language,
            )
            return cached_resp.model_copy(
                update={
                    "execution_metadata": {
                        **cached_resp.execution_metadata,
                        "cache_hit": True,
                        "total_duration_ms": total_ms,
                    }
                }
            )

        # Step 2: Review Extraction Agent
        t1 = time.perf_counter()
        try:
            extraction: ReviewExtractionResult = self._run_with_retry(
                lambda: self.review_extractor.extract(
                    plan=plan,
                    filters=request.filters,
                    top_k=max(effective_top_k + len(plan.exclude_restaurant_ids), 6),
                    overfetch_k=60,
                    min_similarity=self.settings.SIMILARITY_THRESHOLD,
                )
            )
            steps.append(
                ExecutionStepState(
                    step_id="review_extraction",
                    agent_name=self.review_extractor.name,
                    label="Extracting restaurant reviews",
                    status="completed",
                    duration_ms=round((time.perf_counter() - t1) * 1000, 2),
                    detail=f"Extracted {len(extraction.restaurants)} unique candidate(s); removed {extraction.duplicates_removed} duplicate(s)",
                )
            )
        except CollectionNotFoundError as exc:
            steps.append(
                ExecutionStepState(
                    step_id="review_extraction",
                    agent_name=self.review_extractor.name,
                    label="Extracting restaurant reviews",
                    status="failed",
                    duration_ms=round((time.perf_counter() - t1) * 1000, 2),
                    detail=str(exc),
                )
            )
            return AgenticRecommendResponse(
                status="error",
                message="Restaurant search index is currently unavailable.",
                restaurants=[],
                execution_metadata={"error": str(exc)},
                steps=steps,
            )
        except Exception as exc:
            logger.exception("Review Extraction Agent failed: %s", exc)
            steps.append(
                ExecutionStepState(
                    step_id="review_extraction",
                    agent_name=self.review_extractor.name,
                    label="Extracting restaurant reviews",
                    status="failed",
                    duration_ms=round((time.perf_counter() - t1) * 1000, 2),
                    detail=str(exc),
                )
            )
            return AgenticRecommendResponse(
                status="error",
                message="Failed to retrieve restaurant reviews.",
                restaurants=[],
                execution_metadata={"error": str(exc)},
                steps=steps,
            )

        candidates: List[ExtractedRestaurantEvidence] = extraction.restaurants
        _enrich_extracted_candidates_from_sqlite(candidates, self.sqlite_db_path)
        if not candidates:
            no_match_msg = _build_no_match_message(plan, candidates_count=0)
            return AgenticRecommendResponse(
                status="no_matches",
                language=plan.language,
                message=no_match_msg,
                restaurants=[],
                agent_summary={"review_extraction": "0 matching candidates"},
                execution_metadata={"total_duration_ms": round((time.perf_counter() - pipeline_t0) * 1000, 2)},
                steps=steps,
            )

        # Steps 3, 4, 5: Concurrent Food, Experience, and Value Agents
        aspects_by_id: Dict[str, Dict[str, AspectAnalysisResult]] = {c.restaurant_id: {} for c in candidates}
        t_aspects = time.perf_counter()
        food_failures = exp_failures = val_failures = 0

        food_futs = {c.restaurant_id: self._pool.submit(self.food_agent.analyze, c, plan.language) for c in candidates}
        exp_futs = {c.restaurant_id: self._pool.submit(self.experience_agent.analyze, c, plan.language) for c in candidates}
        val_futs = {c.restaurant_id: self._pool.submit(self.value_agent.analyze, c, plan) for c in candidates}

        for c in candidates:
            rid = c.restaurant_id
            try:
                aspects_by_id[rid]["food"] = food_futs[rid].result(timeout=self.agent_timeout_seconds)
            except (FuturesTimeoutError, Exception) as exc:
                food_failures += 1
                aspects_by_id[rid]["food"] = self._safe_aspect_fallback(rid, self.food_agent.name, type(exc).__name__)

            try:
                aspects_by_id[rid]["experience"] = exp_futs[rid].result(timeout=self.agent_timeout_seconds)
            except (FuturesTimeoutError, Exception) as exc:
                exp_failures += 1
                aspects_by_id[rid]["experience"] = self._safe_aspect_fallback(rid, self.experience_agent.name, type(exc).__name__)

            try:
                aspects_by_id[rid]["value"] = val_futs[rid].result(timeout=self.agent_timeout_seconds)
            except (FuturesTimeoutError, Exception) as exc:
                val_failures += 1
                aspects_by_id[rid]["value"] = self._safe_aspect_fallback(rid, self.value_agent.name, type(exc).__name__)

        aspect_ms = round((time.perf_counter() - t_aspects) * 1000, 2)
        steps.extend(
            [
                ExecutionStepState(
                    step_id="food_analysis",
                    agent_name=self.food_agent.name,
                    label="Analysing food quality",
                    status="partial" if food_failures else "completed",
                    duration_ms=aspect_ms,
                    detail=f"Evaluated {len(candidates)} restaurant(s)",
                ),
                ExecutionStepState(
                    step_id="experience_analysis",
                    agent_name=self.experience_agent.name,
                    label="Analysing ambience and service",
                    status="partial" if exp_failures else "completed",
                    duration_ms=aspect_ms,
                    detail=f"Evaluated ambience, service & cleanliness for {len(candidates)} restaurant(s)",
                ),
                ExecutionStepState(
                    step_id="value_analysis",
                    agent_name=self.value_agent.name,
                    label="Evaluating value for money",
                    status="partial" if val_failures else "completed",
                    duration_ms=aspect_ms,
                    detail=f"Evaluated pricing & value for {len(candidates)} restaurant(s)",
                ),
            ]
        )

        # Step 6: Evidence Verification Agent
        t_ver = time.perf_counter()
        verifications_by_id: Dict[str, VerifiedRestaurantEvidence] = {}
        verified_count = 0
        for c in candidates:
            ver = self.evidence_verifier.verify(
                c,
                aspects_by_id[c.restaurant_id],
                plan.language,
                occasion=plan.occasion,
                requested_location=plan.location,
            )
            verifications_by_id[c.restaurant_id] = ver
            if ver.verified:
                verified_count += 1
        steps.append(
            ExecutionStepState(
                step_id="evidence_verification",
                agent_name=self.evidence_verifier.name,
                label="Verifying evidence",
                status="completed",
                duration_ms=round((time.perf_counter() - t_ver) * 1000, 2),
                detail=f"{verified_count}/{len(candidates)} candidate(s) passed evidence grounding",
            )
        )

        # Step 7: Decision and Ranking Agent
        t_dec = time.perf_counter()
        ranked = self.decision_agent.decide(
            plan=plan,
            candidates=candidates,
            aspects_by_id=aspects_by_id,
            verifications_by_id=verifications_by_id,
            top_k=effective_top_k,
            min_similarity=self.settings.SIMILARITY_THRESHOLD,
        )
        steps.append(
            ExecutionStepState(
                step_id="decision_ranking",
                agent_name=self.decision_agent.name,
                label="Generating final recommendations",
                status="completed",
                duration_ms=round((time.perf_counter() - t_dec) * 1000, 2),
                detail=f"Selected {len(ranked)} verified recommendation(s)",
            )
        )

        llm_calls = int(getattr(self.decision_agent, "last_llm_calls", 0) or 0)
        groq_ms = round(float(getattr(self.decision_agent, "last_groq_ms", 0.0) or 0.0), 2)
        stage_timings = {s.step_id: s.duration_ms for s in steps}

        if not ranked:
            total_ms = round((time.perf_counter() - pipeline_t0) * 1000, 2)
            logger.info(
                "agentic_pipeline_timing status=no_matches total_ms=%.2f cache_hit=False llm_calls=%d groq_ms=%.2f lang=%s stages=%s",
                total_ms,
                llm_calls,
                groq_ms,
                plan.language,
                stage_timings,
            )
            no_match_msg = _build_no_match_message(plan, candidates_count=len(candidates))
            no_match_resp = AgenticRecommendResponse(
                status="no_matches",
                language=plan.language,
                message=no_match_msg,
                restaurants=[],
                agent_summary={
                    "coordinator": plan.model_dump(exclude_none=True),
                    "candidates_evaluated": len(candidates),
                    "verified_candidates": verified_count,
                },
                execution_metadata={
                    "total_duration_ms": total_ms,
                    "scoring_weights": plan.scoring_weights,
                    "cache_hit": False,
                    "llm_calls": llm_calls,
                    "groq_ms": groq_ms,
                    "stage_timings_ms": stage_timings,
                },
                steps=steps,
            )
            self._response_cache.set(cache_key, no_match_resp)
            return no_match_resp

        t_sqlite = time.perf_counter()
        resp = AgenticRecommendResponse(
            status="success",
            agentic_mode=True,
            language=plan.language,
            message=(
                "Note: VibeFinder's dataset contains restaurant dining venues (not lodging hotels). "
                "Here are verified dining matches:"
                if plan.is_hotel_query
                else None
            ),
            restaurants=ranked,
            agent_summary={
                "coordinator": plan.model_dump(exclude_none=True),
                "candidates_evaluated": len(candidates),
                "verified_candidates": verified_count,
                "duplicates_removed": extraction.duplicates_removed,
            },
            execution_metadata={
                "total_duration_ms": round((time.perf_counter() - pipeline_t0) * 1000, 2),
                "scoring_weights": plan.scoring_weights,
                "groq_enabled": self.settings.is_groq_configured,
                "cache_hit": False,
                "llm_calls": llm_calls,
                "groq_ms": groq_ms,
                "stage_timings_ms": stage_timings,
            },
            steps=steps,
        )
        enriched = enrich_agentic_locations_from_sqlite(resp, self.sqlite_db_path)
        sqlite_ms = round((time.perf_counter() - t_sqlite) * 1000, 2)
        total_ms = round((time.perf_counter() - pipeline_t0) * 1000, 2)
        enriched.execution_metadata["sqlite_ms"] = sqlite_ms
        enriched.execution_metadata["total_duration_ms"] = total_ms
        logger.info(
            "agentic_pipeline_timing status=success total_ms=%.2f cache_hit=False llm_calls=%d groq_ms=%.2f sqlite_ms=%.2f lang=%s stages=%s",
            total_ms,
            llm_calls,
            groq_ms,
            sqlite_ms,
            plan.language,
            stage_timings,
        )
        self._response_cache.set(cache_key, enriched)
        return enriched
