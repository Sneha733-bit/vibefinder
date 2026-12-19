"""Tests for occasion-aware intent detection, evidence verification, and mandatory gating."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.agentic import AgenticRecommendRequest
from app.services.agent_orchestrator import AgentOrchestrator
from app.services.guardrails import GuardedRecommendationService, build_emotion_occasion_signal
from app.services.occasion_intelligence import detect_occasion_intent, evaluate_occasion_evidence
from app.services.recommendation_service import (
    RecommendationService,
    _LLMRecommendationItem,
    _LLMRecommendationPayload,
)
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)


def _make_candidate(rid: str, name: str, review_text: str, similarity: float = 0.86) -> RestaurantRetrievalResult:
    chunks = (
        [
            RetrievedChunk(
                chunk_id=f"c_{rid}",
                chunk_type="review_evidence",
                document=review_text,
                sentiment_bucket="positive",
                cosine_distance=round(1.0 - similarity, 4),
                cosine_similarity=similarity,
            )
        ]
        if review_text
        else []
    )
    return RestaurantRetrievalResult(
        restaurant_id=rid,
        restaurant_name=name,
        location="Koramangala",
        cuisine="North Indian",
        cost=900,
        rating=4.4,
        best_similarity=similarity,
        matched_chunk_count=len(chunks),
        has_sufficient_evidence=bool(chunks),
        review_chunks=chunks,
    )


def test_occasion_intent_detection_and_evidence_classification() -> None:
    """Explicit occasion intent is preserved and food-only praise is never treated as birthday evidence."""
    assert detect_occasion_intent("Find a restaurant for my birthday.") == "Birthday"
    assert detect_occasion_intent("anniversary dinner for two") == "Anniversary"
    assert detect_occasion_intent("best biryani nearby") is None

    food_only = evaluate_occasion_evidence("Birthday", ["Food is awesome, loved it."])
    assert food_only.evidence_level == "none"
    assert food_only.suitability_status == "unknown"
    assert food_only.confidence == 0.0

    indirect = evaluate_occasion_evidence("Birthday", ["Spacious group dining with music and celebration vibe."])
    assert indirect.evidence_level == "indirect"
    assert indirect.suitability_status == "indirect"
    assert "indirect" in indirect.explanation.lower()

    explicit = evaluate_occasion_evidence("Birthday", ["Booked this place for a birthday party and cake cutting."])
    assert explicit.evidence_level == "explicit"
    assert explicit.suitability_status == "confirmed"


def test_hotel_durga_shree_grand_excluded_from_birthday_but_allowed_for_general_query() -> None:
    """Hotel Durga Shree Grand with only food praise must not be returned for Birthday queries."""
    durga = _make_candidate("r_durga", "Hotel Durga Shree Grand", "Food is awesome, loved it.", similarity=0.91)
    indirect_spot = _make_candidate(
        "r_ind",
        "Celebration Terrace",
        "Spacious group dining, great party vibe and music.",
        similarity=0.80,
    )
    explicit_spot = _make_candidate(
        "r_exp",
        "Birthday Bistro",
        "Perfect birthday celebration spot with birthday cake and decorations.",
        similarity=0.78,
    )

    # 1. Build emotion/occasion signal on Hotel Durga Shree Grand for Birthday -> unknown / none
    sig = build_emotion_occasion_signal("Find a restaurant for my birthday.", "Birthday", durga)
    assert sig.occasion == "Birthday"
    assert sig.suitability_status == "unknown"
    assert sig.evidence_level == "none"

    # 2. 7-Agent Orchestrator: Hotel Durga Shree Grand excluded; explicit ranked before indirect
    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(
                status="ok",
                query_used=kwargs.get("query", ""),
                results=[durga, indirect_spot, explicit_spot],
            )

    orch = AgentOrchestrator(retriever=_FakeRetriever(), settings=Settings(_env_file=None, GROQ_API_KEY=None))
    resp = orch.run(AgenticRecommendRequest(query="Find a restaurant for my birthday."))
    assert resp.status == "success"
    names = [r.name for r in resp.restaurants]
    assert "Hotel Durga Shree Grand" not in names
    assert names[0] == "Birthday Bistro"
    assert resp.restaurants[0].occasion == "Birthday"
    assert resp.restaurants[0].occasion_evidence_level == "explicit"
    assert "Celebration Terrace" in names
    assert resp.restaurants[1].occasion_evidence_level == "indirect"
    assert "indirect" in resp.restaurants[1].explanation.lower()

    # 3. Birthday query when ONLY food-only Hotel Durga Shree Grand is retrieved -> no_matches
    class _DurgaOnlyRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[durga])

    orch_only = AgentOrchestrator(retriever=_DurgaOnlyRetriever(), settings=Settings(_env_file=None, GROQ_API_KEY=None))
    no_match = orch_only.run(AgenticRecommendRequest(query="Find a restaurant for my birthday."))
    assert no_match.status == "no_matches"
    assert no_match.restaurants == []

    # 4. General restaurant query WITHOUT an occasion -> Hotel Durga Shree Grand IS returned
    gen_resp = orch_only.run(AgenticRecommendRequest(query="Best food restaurant"))
    assert gen_resp.status == "success"
    assert len(gen_resp.restaurants) == 1
    assert gen_resp.restaurants[0].name == "Hotel Durga Shree Grand"


def test_anniversary_unrelated_and_unknown_suitability_blocked_in_recommend_api() -> None:
    """POST /api/recommend excludes unrelated/unknown occasion matches even if LLM suggests them."""
    unrelated = _make_candidate("r_u", "Hotel Durga Shree Grand", "Food is awesome, loved it.", similarity=0.89)
    no_rev = _make_candidate("r_empty", "Silent Cafe", "", similarity=0.85)

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[unrelated, no_rev])

    class _MockLLMRecService(RecommendationService):
        def generate(self, user_query, occasion, retrieval_response, language="en"):
            from app.models.recommendation import RecommendationResponse, RestaurantRecommendation

            return RecommendationResponse(
                status="ok",
                user_query=user_query,
                occasion=occasion,
                recommendations=[
                    RestaurantRecommendation(
                        restaurant_id="r_u",
                        restaurant_name="Hotel Durga Shree Grand",
                        match_reason="Great food.",
                        positive_evidence="Food is awesome, loved it.",
                        occasion_suitability="Positive review about food quality, but no anniversary evidence.",
                        evidence_confidence="high",
                        source_chunk_ids=["c_r_u"],
                    )
                ],
                model_used="mock",
            )

    settings = Settings(_env_file=None, GROQ_API_KEY=None)
    app = create_app(settings=settings)
    app.state.retriever = _FakeRetriever()
    app.state.guarded_service = GuardedRecommendationService(
        settings=settings,
        recommendation_service=_MockLLMRecService(settings=settings),
    )

    with TestClient(app) as client:
        res = client.post("/api/recommend", json={"query": "Anniversary dinner for my wife"})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "insufficient_evidence"
        assert body["occasion"] == "Anniversary"
        assert body["recommendations"] == []
