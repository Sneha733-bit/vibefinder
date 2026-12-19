"""Comprehensive tests for VibeFinder's Multi-Agent AI Review Intelligence System."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.agents.coordinator import CoordinatorAgent
from app.agents.decision_agent import DecisionAndRankingAgent
from app.agents.evidence_verifier import EvidenceVerificationAgent
from app.agents.experience_agent import ExperienceIntelligenceAgent
from app.agents.food_agent import FoodIntelligenceAgent
from app.agents.review_extractor import ReviewExtractionAgent
from app.agents.value_agent import ValueIntelligenceAgent
from app.config import Settings
from app.main import create_app
from app.models.agentic import (
    AgenticRecommendRequest,
    AspectAnalysisResult,
    ExtractedEvidenceItem,
    ExtractedRestaurantEvidence,
)
from app.services.agent_orchestrator import AgentOrchestrator
from app.services.retrieval_service import (
    CollectionNotFoundError,
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _sample_extracted_restaurant(
    rid: str = "r1",
    name: str = "Bistro Ember",
    similarity: float = 0.86,
    cost: int | None = 900,
    rating: float | None = 4.4,
    address: str | None = "12 Church Street, Bangalore",
    items: list[ExtractedEvidenceItem] | None = None,
) -> ExtractedRestaurantEvidence:
    default_items = [
        ExtractedEvidenceItem(
            chunk_id="chk_food_1",
            chunk_type="review_evidence",
            text="Delicious fresh pasta, generous portion, and great taste.",
            sentiment_bucket="positive",
            cosine_similarity=0.86,
        ),
        ExtractedEvidenceItem(
            chunk_id="chk_exp_1",
            chunk_type="review_evidence",
            text="Cozy candlelit ambience, clean seating, and friendly staff with quick service.",
            sentiment_bucket="positive",
            cosine_similarity=0.84,
        ),
        ExtractedEvidenceItem(
            chunk_id="chk_val_1",
            chunk_type="review_evidence",
            text="Reasonably priced and definitely worth it for a birthday dinner.",
            sentiment_bucket="positive",
            cosine_similarity=0.80,
        ),
    ]
    return ExtractedRestaurantEvidence(
        restaurant_id=rid,
        restaurant_name=name,
        location="Church Street",
        address=address,
        cuisine="Italian, Continental",
        cost=cost,
        rating=rating,
        review_count=42,
        best_similarity=similarity,
        evidence_items=default_items if items is None else items,
    )


def test_coordinator_agent_planning_greetings_and_ood() -> None:
    """Coordinator extracts requirements, detects comparison, greets warmly, and flags OOD."""
    coord = CoordinatorAgent()

    greet = coord.create_plan("hi bro")
    assert greet.is_greeting is True
    assert greet.greeting_reply is not None

    ood = coord.create_plan("What is the capital of France?")
    assert ood.is_out_of_domain is True

    plan = coord.create_plan("Compare birthday Italian restaurants with cozy ambience under 1200")
    assert plan.is_greeting is False
    assert plan.is_out_of_domain is False
    assert plan.is_comparison_query is True
    assert plan.occasion == "Birthday"
    assert plan.cuisine == "Italian"
    assert plan.max_cost == 1200
    assert plan.mood == "cozy & peaceful"
    assert abs(sum(plan.scoring_weights.values()) - 1.0) < 0.02


def test_review_extraction_agent_deduplicates_reviews_and_branches() -> None:
    """ReviewExtractionAgent removes duplicate review chunks and duplicate restaurant branches."""
    dup_chunk_1 = RetrievedChunk(
        chunk_id="c1",
        chunk_type="review_evidence",
        document="[abc12345] Cozy candlelit tables and fresh pasta.",
        sentiment_bucket="positive",
        cosine_distance=0.14,
        cosine_similarity=0.86,
    )
    dup_chunk_2 = RetrievedChunk(
        chunk_id="c2",
        chunk_type="review_evidence",
        document="Cozy candlelit tables and fresh pasta.",
        sentiment_bucket="positive",
        cosine_distance=0.15,
        cosine_similarity=0.85,
    )
    r1 = RestaurantRetrievalResult(
        restaurant_id="r1",
        restaurant_name="Cafe Aurora",
        location="Indiranagar",
        best_similarity=0.86,
        matched_chunk_count=2,
        has_sufficient_evidence=True,
        review_chunks=[dup_chunk_1, dup_chunk_2],
    )
    r1_dup_branch = r1.model_copy(update={"restaurant_id": "r1_b", "best_similarity": 0.80})

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used="cozy pasta", results=[r1, r1_dup_branch])

    agent = ReviewExtractionAgent(_FakeRetriever())  # type: ignore[arg-type]
    plan = CoordinatorAgent().create_plan("cozy pasta")
    res = agent.extract(plan)
    assert len(res.restaurants) == 1
    assert len(res.restaurants[0].evidence_items) == 1
    assert res.duplicates_removed == 2
    assert "[abc12345]" not in res.restaurants[0].evidence_items[0].text


def test_food_experience_and_value_agents_and_missing_evidence() -> None:
    """Specialised aspect agents score evidence and return Insufficient evidence when missing."""
    rest = _sample_extracted_restaurant()
    plan = CoordinatorAgent().create_plan("birthday dinner under 1200")

    food_res = FoodIntelligenceAgent().analyze(rest)
    exp_res = ExperienceIntelligenceAgent().analyze(rest)
    val_res = ValueIntelligenceAgent().analyze(rest, plan)

    assert food_res.has_sufficient_evidence is True
    assert food_res.aspect_score is not None and food_res.aspect_score >= 4.0
    assert exp_res.sub_scores["ambience"] is not None
    assert exp_res.sub_scores["service"] is not None
    assert val_res.aspect_score is not None and val_res.aspect_score >= 4.0

    empty_rest = _sample_extracted_restaurant(cost=None, items=[])
    empty_food = FoodIntelligenceAgent().analyze(empty_rest)
    empty_exp = ExperienceIntelligenceAgent().analyze(empty_rest)
    empty_val = ValueIntelligenceAgent().analyze(empty_rest, plan)

    assert empty_food.aspect_score is None
    assert empty_food.overall_assessment == "Insufficient evidence"
    assert empty_exp.aspect_score is None
    assert empty_exp.overall_assessment == "Insufficient evidence"
    assert empty_val.aspect_score is None
    assert empty_val.overall_assessment == "Insufficient evidence"


def test_evidence_verification_agent_rejects_ungrounded_and_flags_contradictions() -> None:
    """EvidenceVerificationAgent catches contradictions, rejects wrong/ungrounded claims, and flags missing fields."""
    items = [
        ExtractedEvidenceItem(
            chunk_id="c_pos",
            chunk_type="review_evidence",
            text="Delicious pasta and cozy interior.",
            sentiment_bucket="positive",
            cosine_similarity=0.84,
        ),
        ExtractedEvidenceItem(
            chunk_id="c_neg",
            chunk_type="review_evidence",
            text="Slow service and long wait on weekends.",
            sentiment_bucket="negative",
            cosine_similarity=0.79,
        ),
    ]
    rest = _sample_extracted_restaurant(rating=None, cost=None, address=None, items=items)
    rest.location = None

    aspects = {
        "food": AspectAnalysisResult(
            restaurant_id="r1",
            agent_name="Food Intelligence Agent",
            aspect_score=4.5,
            positive_evidence=["Delicious pasta and cozy interior.", "Fabricated claim never seen in reviews."],
            negative_evidence=[],
            overall_assessment="Good food.",
            confidence=0.8,
            has_sufficient_evidence=True,
            source_chunk_ids=["c_pos", "unknown_chunk_999"],
        ),
        "experience": AspectAnalysisResult(
            restaurant_id="wrong_restaurant_id",
            agent_name="Experience Intelligence Agent",
            aspect_score=3.0,
            positive_evidence=[],
            negative_evidence=["Slow service and long wait on weekends."],
            overall_assessment="Mixed.",
            confidence=0.6,
            has_sufficient_evidence=True,
            source_chunk_ids=["c_neg"],
        ),
        "value": AspectAnalysisResult(
            restaurant_id="r1",
            agent_name="Value Intelligence Agent",
            aspect_score=None,
            overall_assessment="Insufficient evidence",
            confidence=0.0,
            has_sufficient_evidence=False,
            source_chunk_ids=[],
        ),
    }

    ver = EvidenceVerificationAgent().verify(rest, aspects)
    assert ver.verified is True
    assert len(ver.rejected_claims) >= 2
    assert "rating" in ver.missing_fields
    assert "cost" in ver.missing_fields
    assert "address" in ver.missing_fields

    # Missing reviews -> verified=False
    no_reviews_rest = _sample_extracted_restaurant(items=[])
    ver_empty = EvidenceVerificationAgent().verify(
        no_reviews_rest,
        {
            "food": FoodIntelligenceAgent().analyze(no_reviews_rest),
            "experience": ExperienceIntelligenceAgent().analyze(no_reviews_rest),
            "value": ValueIntelligenceAgent().analyze(no_reviews_rest, CoordinatorAgent().create_plan("pasta")),
        },
    )
    assert ver_empty.verified is False
    assert ver_empty.confidence == 0.0


def test_decision_agent_handles_invalid_llm_output_and_ranks_verified() -> None:
    """DecisionAndRankingAgent rejects weak matches and falls back gracefully on invalid Groq JSON."""
    r1 = _sample_extracted_restaurant(rid="r1", name="Top Spot", similarity=0.88)
    r2_weak = _sample_extracted_restaurant(rid="r2", name="Weak Spot", similarity=0.20)
    plan = CoordinatorAgent().create_plan("cozy Italian dinner")

    aspects_by_id = {}
    ver_by_id = {}
    for r in (r1, r2_weak):
        asp = {
            "food": FoodIntelligenceAgent().analyze(r),
            "experience": ExperienceIntelligenceAgent().analyze(r),
            "value": ValueIntelligenceAgent().analyze(r, plan),
        }
        aspects_by_id[r.restaurant_id] = asp
        ver_by_id[r.restaurant_id] = EvidenceVerificationAgent().verify(r, asp)

    settings = Settings(_env_file=None, GROQ_API_KEY="gsk_fake_test_key")
    decision_agent = DecisionAndRankingAgent(settings=settings)

    bad_llm_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="NOT_JSON"))])
    with patch("groq.Groq") as mock_groq:
        mock_groq.return_value.chat.completions.create.return_value = bad_llm_resp
        ranked = decision_agent.decide(
            plan=plan,
            candidates=[r1, r2_weak],
            aspects_by_id=aspects_by_id,
            verifications_by_id=ver_by_id,
            top_k=3,
            min_similarity=0.35,
        )

    assert len(ranked) == 1
    assert ranked[0].name == "Top Spot"
    assert ranked[0].google_maps_url is not None
    assert "Top+Spot" in ranked[0].google_maps_url


def test_orchestrator_handles_agent_failure_gracefully() -> None:
    """Orchestrator degrades gracefully when an aspect agent fails instead of crashing."""
    r1 = RestaurantRetrievalResult(
        restaurant_id="r1",
        restaurant_name="Resilient Bistro",
        location="Indiranagar",
        best_similarity=0.84,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id="c1",
                chunk_type="review_evidence",
                document="Cozy ambience, great service, and delicious pasta.",
                sentiment_bucket="positive",
                cosine_distance=0.16,
                cosine_similarity=0.84,
            )
        ],
    )

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used="cozy pasta", results=[r1])

    orch = AgentOrchestrator(
        retriever=_FakeRetriever(),  # type: ignore[arg-type]
        settings=Settings(_env_file=None, GROQ_API_KEY=None),
    )
    orch.food_agent.analyze = MagicMock(side_effect=RuntimeError("food timeout"))  # type: ignore[method-assign]

    resp = orch.run(AgenticRecommendRequest(query="cozy pasta in Indiranagar"))
    assert resp.status == "success"
    assert len(resp.restaurants) == 1
    assert resp.restaurants[0].food_score is None
    food_step = next(s for s in resp.steps if s.step_id == "food_analysis")
    assert food_step.status == "partial"


def test_agentic_api_and_chatbot_comparison_and_frontend_html() -> None:
    """POST /api/agentic/recommend and POST /api/chat comparison queries work end-to-end."""
    r1 = RestaurantRetrievalResult(
        restaurant_id="r1",
        restaurant_name="Amber Kitchen",
        location="Koramangala",
        cuisine="North Indian",
        cost=900,
        rating=4.3,
        best_similarity=0.87,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id="c1",
                chunk_type="review_evidence",
                document="Delicious North Indian food, cozy ambience, attentive service, and great for birthday celebrations.",
                sentiment_bucket="positive",
                cosine_distance=0.13,
                cosine_similarity=0.87,
            )
        ],
    )

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            if "martian" in (kwargs.get("query") or "").lower():
                return RetrievalResponse(status="no_results", query_used=kwargs.get("query", ""), results=[])
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[r1])

    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    app.state.retriever = _FakeRetriever()

    with TestClient(app) as client:
        ok_res = client.post("/api/agentic/recommend", json={"query": "birthday dinner with good food and ambience"})
        assert ok_res.status_code == 200
        ok_body = ok_res.json()
        assert ok_body["status"] == "success"
        assert ok_body["agentic_mode"] is True
        assert len(ok_body["restaurants"]) == 1
        assert ok_body["restaurants"][0]["name"] == "Amber Kitchen"
        assert len(ok_body["steps"]) == 7

        no_match = client.post("/api/agentic/recommend", json={"query": "martian food restaurant"})
        assert no_match.status_code == 200
        assert no_match.json()["status"] == "no_matches"
        assert no_match.json()["restaurants"] == []

        ood = client.post("/api/agentic/recommend", json={"query": "What is the capital of France?"})
        assert ood.status_code == 200
        assert ood.json()["status"] == "out_of_domain"
        assert ood.json()["restaurants"] == []

        greet = client.post("/api/agentic/recommend", json={"query": "hi bro"})
        assert greet.status_code == 200
        assert greet.json()["status"] == "greeting"
        assert greet.json()["restaurants"] == []

        chat_greet = client.post("/api/chat", json={"message": "hi bro"})
        assert chat_greet.status_code == 200
        assert chat_greet.json()["status"] == "greeting"
        assert chat_greet.json()["recommendations"] == []

        chat_cmp = client.post("/api/chat", json={"message": "Compare the food and ambience of these restaurants."})
        assert chat_cmp.status_code == 200
        cmp_body = chat_cmp.json()
        assert cmp_body["status"] == "ok"
        assert len(cmp_body["recommendations"]) == 1
        assert cmp_body["recommendations"][0]["food_score"] is not None

        chat_kn = client.post(
            "/api/chat",
            json={"message": "ಒಳ್ಳೆಯ ಊಟ ಮತ್ತು ಸುಂದರವಾದ ವಾತಾವರಣ ಇರುವ ರೆಸ್ಟೋರೆಂಟ್ ಹುಡುಕಿ.", "language": "kn"},
        )
        assert chat_kn.status_code == 200
        kn_body = chat_kn.json()
        assert kn_body["status"] == "ok"
        assert kn_body["language"] == "kn"
        assert kn_body["recommendations"][0]["food_score"] is not None
        assert kn_body["recommendations"][0]["ambience_score"] is not None

    # Missing Chroma collection returns 503 cleanly
    class _BrokenRetriever:
        def retrieve(self, **kwargs):
            raise CollectionNotFoundError("Missing collection")

    app2 = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    app2.state.retriever = _BrokenRetriever()
    with TestClient(app2) as client2:
        err_res = client2.post("/api/agentic/recommend", json={"query": "cozy italian restaurant"})
        assert err_res.status_code == 503

    html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="multi-agent-intelligence"' not in html
    assert 'id="agenticForm"' not in html
    assert 'id="agenticStepsPanel"' not in html
    assert 'id="chatbotPanel"' in html
    assert html.count('id="chatbotToggleBtn"') == 1


def test_bounded_ttl_cache_and_orchestrator_cache_hit_timings() -> None:
    """BoundedTTLCache respects TTL/eviction and AgentOrchestrator records stage timings and cache hits."""
    from app.services.cache import BoundedTTLCache, build_cache_key

    cache = BoundedTTLCache(max_entries=2, ttl_seconds=60.0)
    k1 = build_cache_key("q1", {"cost": 500})
    k2 = build_cache_key("q2", {"cost": 800})
    k3 = build_cache_key("q3", {"cost": 1000})

    cache.set(k1, "v1")
    cache.set(k2, "v2")
    assert cache.get(k1) == "v1"
    cache.set(k3, "v3")  # evicts least-recently-used k2
    assert cache.get(k2) is None
    assert cache.get(k1) == "v1"
    assert cache.get(k3) == "v3"

    r1 = RestaurantRetrievalResult(
        restaurant_id="r1",
        restaurant_name="Amber Kitchen",
        location="Koramangala",
        cuisine="North Indian",
        cost=900,
        rating=4.3,
        best_similarity=0.87,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id="c1",
                chunk_type="review_evidence",
                document="Delicious North Indian food, cozy ambience, attentive service, and great for birthday celebrations.",
                sentiment_bucket="positive",
                cosine_distance=0.13,
                cosine_similarity=0.87,
            )
        ],
    )

    class _CountingRetriever:
        def __init__(self) -> None:
            self.calls = 0

        def retrieve(self, **kwargs):
            self.calls += 1
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[r1])

    retriever = _CountingRetriever()
    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    app.state.retriever = retriever

    with TestClient(app) as client:
        first = client.post("/api/agentic/recommend", json={"query": "birthday dinner with good food"})
        assert first.status_code == 200
        first_meta = first.json()["execution_metadata"]
        assert first_meta["cache_hit"] is False
        assert "stage_timings_ms" in first_meta
        assert first_meta["llm_calls"] == 0

        second = client.post("/api/agentic/recommend", json={"query": "birthday dinner with good food"})
        assert second.status_code == 200
        second_meta = second.json()["execution_metadata"]
        assert second_meta["cache_hit"] is True
        assert retriever.calls == 1

