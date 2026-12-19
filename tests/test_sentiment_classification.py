"""Tests for context-aware 4-category sentiment classification and My China evidence accuracy."""

from app.config import Settings
from app.models.agentic import AgenticRecommendRequest
from app.services.agent_orchestrator import AgentOrchestrator
from app.services.guardrails import (
    _classify_chunks_4way,
    build_deterministic_fallback,
)
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)
from app.services.sentiment_intelligence import analyze_review_sentiment


def test_my_china_quiet_slow_music_not_negative() -> None:
    """My China 4.0-rated review with 'quiet' and 'slow Chinese music' must never be labelled Negative."""
    text = "A nice quiet place with a good ambience and slow Chinese music in the background."
    res = analyze_review_sentiment(text)
    assert res.overall == "Positive"
    assert res.aspects.ambience == "Positive"
    assert res.negative_signals == 0
    assert res.matched_negative == []

    # Even if ChromaDB chunk had sentiment_bucket='negative' (e.g. from noisy rating bucket),
    # guardrails and 7-agent pipeline must classify by complete review text, not bucket alone.
    chunk = RetrievedChunk(
        chunk_id="c_mychina",
        chunk_type="review_evidence",
        document=text,
        sentiment_bucket="negative",
        cosine_distance=0.14,
        cosine_similarity=0.86,
    )
    pos, neg, neutral, mixed, _ = _classify_chunks_4way([chunk])
    assert len(pos) == 1
    assert neg == []
    assert neutral == []
    assert mixed == []

    cand = RestaurantRetrievalResult(
        restaurant_id="r_mychina",
        restaurant_name="My China",
        location="Indiranagar",
        cuisine="Chinese",
        rating=4.0,
        cost=1400,
        best_similarity=0.86,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[chunk],
    )
    fb = build_deterministic_fallback(
        "quiet chinese restaurant",
        None,
        RetrievalResponse(status="ok", query_used="quiet chinese restaurant", results=[cand]),
        error_message="test",
    )
    assert len(fb.recommendations) == 1
    rec = fb.recommendations[0]
    assert "slow chinese music" in rec.positive_evidence.lower()
    assert rec.negative_evidence is None

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[cand])

    orch = AgentOrchestrator(retriever=_FakeRetriever(), settings=Settings(_env_file=None, GROQ_API_KEY=None))
    ag = orch.run(AgenticRecommendRequest(query="quiet chinese restaurant"))
    assert ag.status == "success"
    assert ag.restaurants[0].negative_findings == []


def test_aspect_based_four_categories_sarcasm_and_rating_independence() -> None:
    """Test Positive, Negative (even with 4.0 rating), Neutral, Mixed, Sarcastic, and Insufficient reviews."""
    # 1. Negative review despite 4.0 restaurant rating
    neg_4 = analyze_review_sentiment("Food was cold and stale, and service was very slow.")
    assert neg_4.overall == "Negative"
    assert neg_4.aspects.food == "Negative"
    assert neg_4.aspects.service == "Negative"

    # 2. Neutral review describing quiet ambience factually
    neutral = analyze_review_sentiment("It is a quiet place with background music and wooden seating.")
    assert neutral.overall == "Neutral"
    assert neutral.negative_signals == 0

    # 3. Positive ambience but negative service -> Ambience Positive, Service Negative, Overall Mixed
    mixed_asp = analyze_review_sentiment("Beautiful ambience but poor service.")
    assert mixed_asp.aspects.ambience == "Positive"
    assert mixed_asp.aspects.service == "Negative"
    assert mixed_asp.overall == "Mixed"

    # 4. Mixed review with food praise and wait complaint
    mixed_food = analyze_review_sentiment("Delicious biryani and fresh naan, however waiting time was long.")
    assert mixed_food.overall == "Mixed"
    assert mixed_food.aspects.food == "Positive"
    assert mixed_food.aspects.service == "Negative"

    # 5. Sarcastic / negative-context positive words & negation
    sarcastic = analyze_review_sentiment("Yeah right, awesome service if you love waiting an hour for cold food.")
    assert sarcastic.overall == "Negative"
    negated = analyze_review_sentiment("The food was not good and not worth the price.")
    assert negated.overall == "Negative"

    # 6. Incomplete / empty review evidence
    empty = analyze_review_sentiment("")
    assert empty.overall == "Uncertain"
    assert empty.positive_signals == 0
    assert empty.negative_signals == 0
