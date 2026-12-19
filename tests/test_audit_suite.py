"""Comprehensive audit tests for negative-review queries, lodging vs dining, 1-star protection, and hard gates."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.agentic import AgenticRecommendRequest
from app.services.agent_orchestrator import AgentOrchestrator
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalFilters,
    RetrievalResponse,
    RetrievedChunk,
)
from app.services.sentiment_intelligence import analyze_review_sentiment


def _cand(
    rid: str,
    name: str,
    review: str,
    *,
    cost: int | None = 800,
    cuisine: str = "North Indian",
    location: str = "Koramangala",
    address: str = "Koramangala, Bengaluru",
    rating: float = 4.1,
) -> RestaurantRetrievalResult:
    return RestaurantRetrievalResult(
        restaurant_id=rid,
        restaurant_name=name,
        location=location,
        address=address,
        listed_in_city="Bengaluru",
        cuisine=cuisine,
        cost=cost,
        rating=rating,
        best_similarity=0.88,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id=f"c_{rid}",
                chunk_type="review_evidence",
                document=review,
                sentiment_bucket="positive",
                cosine_distance=0.12,
                cosine_similarity=0.88,
            )
        ],
    )


def test_negative_review_intent_and_one_star_and_uncertain_sentiment() -> None:
    """Negative-review queries exclude positive-only spots; 1-star reviews are never Positive."""
    one_star = analyze_review_sentiment("Okay.", rating_hint=1.0)
    assert one_star.overall in ("Negative", "Uncertain")
    assert one_star.overall != "Positive"

    uncertain = analyze_review_sentiment("Fine.")
    assert uncertain.overall == "Uncertain"

    pos_only = _cand("r_pos", "Happy Kitchen", "Amazing food and wonderful staff.")
    neg_spot = _cand("r_neg", "Slow Spot", "Very poor quality and slow service, I will not recommend this place.")

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[pos_only, neg_spot])

    orch = AgentOrchestrator(retriever=_FakeRetriever(), settings=Settings(_env_file=None, GROQ_API_KEY=None))
    res = orch.run(AgenticRecommendRequest(query="Find restaurants with negative customer reviews"))
    assert res.status == "success"
    names = [r.name for r in res.restaurants]
    assert names == ["Slow Spot"]
    assert len(res.restaurants[0].negative_findings) >= 1


def test_lodging_only_hotel_query_and_budget_cuisine_hard_gates() -> None:
    """Lodging-only hotel queries explain the dataset scope; budget & cuisine act as hard gates."""
    expensive_italian = _cand("r1", "Pricey Trattoria", "Great pasta and cozy ambience.", cost=2200, cuisine="Italian")
    budget_italian = _cand("r2", "Cozy Pasta", "Delicious pasta and warm ambience.", cost=850, cuisine="Italian")
    budget_indian = _cand("r3", "Spice Hub", "Tasty curry and friendly staff.", cost=700, cuisine="North Indian")

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(
                status="ok",
                query_used=kwargs.get("query", ""),
                results=[expensive_italian, budget_italian, budget_indian],
            )

    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    app.state.retriever = _FakeRetriever()

    with TestClient(app) as client:
        lodging = client.post("/api/chat", json={"message": "I want to book a room for overnight stay in a hotel"})
        assert lodging.status_code == 200
        assert lodging.json()["status"] == "out_of_domain"
        assert lodging.json()["recommendations"] == []
        assert "restaurant" in lodging.json()["reply"].lower()

        filtered = client.post(
            "/api/agentic/recommend",
            json={
                "query": "Find Italian restaurant under 1000",
                "filters": {"cuisine": "Italian", "max_cost": 1000},
            },
        )
        assert filtered.status_code == 200
        assert [r["name"] for r in filtered.json()["restaurants"]] == ["Cozy Pasta"]

        # Follow-up location change overrides prior context filter
        followup = client.post(
            "/api/chat",
            json={
                "message": "Actually show restaurants in Ooty",
                "filters": {"location": "Koramangala"},
            },
        )
        assert followup.status_code == 200
        assert followup.json()["recommendations"] == []
        assert "ooty" in followup.json()["reply"].lower()


def test_out_of_domain_conversational_queries_never_trigger_retrieval() -> None:
    """Unrelated conversational queries must return out_of_domain without calling ChromaDB retrieval."""
    class _CountingRetriever:
        def __init__(self) -> None:
            self.calls = 0

        def retrieve(self, **kwargs):
            self.calls += 1
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[])

    retriever = _CountingRetriever()
    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    app.state.retriever = retriever

    ood_queries = [
        "So what you fight for me?",
        "Tell me a joke.",
        "Who are you?",
        "What is your favourite movie?",
        "Explain cricket.",
    ]
    with TestClient(app) as client:
        joke_res = client.post("/api/chat", json={"message": "Tell me a joke."})
        assert joke_res.status_code == 200
        assert joke_res.json()["status"] == "out_of_domain"
        assert "haha" in joke_res.json()["reply"].lower()
        assert "hang out with friends" in joke_res.json()["reply"].lower()
        assert joke_res.json()["recommendations"] == []

        movie_res = client.post("/api/chat", json={"message": "What is your favourite movie?"})
        assert movie_res.status_code == 200
        assert movie_res.json()["status"] == "out_of_domain"
        assert "movie" in movie_res.json()["reply"].lower()
        assert movie_res.json()["recommendations"] == []

        hi_res = client.post("/api/chat", json={"message": "Hi bro."})
        assert hi_res.status_code == 200
        assert hi_res.json()["status"] == "greeting"
        assert hi_res.json()["recommendations"] == []

        for q in ood_queries:
            chat_res = client.post("/api/chat", json={"message": q})
            assert chat_res.status_code == 200
            chat_body = chat_res.json()
            assert chat_body["status"] == "out_of_domain", f"Failed for: {q}"
            assert chat_body["recommendations"] == []

            rec_res = client.post("/api/recommend", json={"query": q})
            assert rec_res.status_code == 200
            rec_body = rec_res.json()
            assert rec_body["status"] == "insufficient_evidence", f"Failed /api/recommend for: {q}"
            assert rec_body["recommendations"] == []
            assert rec_body["vibe_rescue"] is None

    assert retriever.calls == 0


def test_hygiene_warning_mixed_review_never_shown_under_positive_evidence() -> None:
    """Mixed review with rats/hygiene warning must separate positive food text from negative hygiene warning."""
    from app.services.guardrails import build_deterministic_fallback

    review_text = (
        "Lovely place to hangout. Rats were running around so be a bit careful. "
        "Otherwise food was decent and quality too."
    )
    sent = analyze_review_sentiment(review_text, rating_hint=4.2)
    assert sent.overall == "Mixed"
    assert sent.has_hygiene_warning is True
    assert any("rats" in cl.lower() for cl in sent.hygiene_warning_clauses)
    assert not any("rats" in cl.lower() for cl in sent.positive_clauses)

    cand = _cand("r_rats", "Hangout Spot", review_text, rating=4.2)
    fb = build_deterministic_fallback(
        "place to hangout",
        None,
        RetrievalResponse(status="ok", query_used="place to hangout", results=[cand]),
        error_message="test",
    )
    assert len(fb.recommendations) == 1
    rec = fb.recommendations[0]
    assert rec.sentiment_category == "Mixed"
    assert "rats" not in rec.positive_evidence.lower()
    assert rec.negative_evidence is not None
    assert "rats" in rec.negative_evidence.lower()

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[cand])

    orch = AgentOrchestrator(retriever=_FakeRetriever(), settings=Settings(_env_file=None, GROQ_API_KEY=None))
    ag = orch.run(AgenticRecommendRequest(query="place to hangout"))
    assert ag.status == "success"
    ag_rest = ag.restaurants[0]
    assert not any("rats" in p.lower() for p in ag_rest.positive_findings)
    assert any("rats" in n.lower() for n in ag_rest.negative_findings)


def test_chatbot_conversation_context_affirmative_and_negative_followups() -> None:
    """Multi-turn chatbot context: joke -> yes bro -> In Bangalore -> Under 1000 -> recommendations, plus No handling."""
    hangout = _cand(
        "r_blr_hangout",
        "Bangalore Hangout Bistro",
        "Fun lively spot for friends and hangout, great food and music.",
        cost=850,
        location="Koramangala",
        address="Koramangala, Bangalore",
    )

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[hangout])

    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    app.state.retriever = _FakeRetriever()

    with TestClient(app) as client:
        # 1. Hi bro -> greeting
        g = client.post("/api/chat", json={"message": "Hi bro", "session_id": "s1"})
        assert g.status_code == 200
        assert g.json()["status"] == "greeting"

        # 2. Tell me a joke -> gives a joke and asks if user wants another; Yes bro -> another joke
        j = client.post("/api/chat", json={"message": "Tell me a joke.", "session_id": "s1"})
        assert j.status_code == 200
        assert j.json()["status"] == "out_of_domain"
        assert "hang out with friends" in j.json()["reply"].lower()

        j2 = client.post("/api/chat", json={"message": "Yes bro.", "session_id": "s1"})
        assert j2.status_code == 200
        assert j2.json()["status"] == "out_of_domain"
        assert j2.json()["reply"] != j.json()["reply"]

        # 3. Movie question -> Yes bro -> continues restaurant discovery, asks area/city
        mv = client.post("/api/chat", json={"message": "What is your favourite movie?", "session_id": "s1"})
        assert mv.status_code == 200
        y = client.post("/api/chat", json={"message": "Yes bro.", "session_id": "s1"})
        assert y.status_code == 200
        assert y.json()["status"] == "clarify"
        assert "area or city" in y.json()["reply"].lower()

        # 4. In Bangalore -> preserves location, asks budget/cuisine
        loc = client.post("/api/chat", json={"message": "In Bangalore", "session_id": "s1"})
        assert loc.status_code == 200
        assert loc.json()["status"] == "clarify"
        assert "bangalore" in loc.json()["reply"].lower()

        # 5. Under ₹1000 -> runs 7-agent pipeline with preserved Bangalore + budget + occasion
        bud = client.post("/api/chat", json={"message": "Under ₹1000", "session_id": "s1"})
        assert bud.status_code == 200
        assert bud.json()["status"] == "ok"
        assert len(bud.json()["recommendations"]) == 1
        assert bud.json()["recommendations"][0]["restaurant_name"] == "Bangalore Hangout Bistro"

        # 6. Negative reply flow ("No bro" / "Illa")
        j2 = client.post("/api/chat", json={"message": "Tell me a joke.", "session_id": "s2"})
        assert j2.json()["status"] == "out_of_domain"
        no_res = client.post("/api/chat", json={"message": "No bro", "session_id": "s2"})
        assert no_res.status_code == 200
        assert no_res.json()["status"] == "clarify"
        assert "no problem" in no_res.json()["reply"].lower()
        assert no_res.json()["recommendations"] == []


