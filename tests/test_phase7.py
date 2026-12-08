"""Phase 7 tests: guardrails, Features A-E, deterministic fallback, and edge cases.

Uses mocked retrieval results and mocked Groq responses—no live API calls,
no model downloads, and no interaction with the Phase 4 ChromaDB collection.
"""

import json
from types import SimpleNamespace

from app.config import Settings
from app.models.recommendation import RecommendationResponse, RestaurantRecommendation
from app.services.guardrails import (
    GuardedRecommendationService,
    build_vibe_truth_report,
    select_hidden_gem,
)
from app.services.recommendation_service import RecommendationService
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)


def _make_candidate(
    rid: str,
    name: str,
    sim: float = 0.85,
    rating: float | None = 4.2,
    cost: int | None = 800,
    location: str | None = "Banashankari",
    cuisine: str | None = "North Indian",
    review_count: int = 20,
    review_chunks: list[RetrievedChunk] | None = None,
) -> RestaurantRetrievalResult:
    if review_chunks is None:
        review_chunks = [
            RetrievedChunk(
                chunk_id=f"rev_{rid}_1",
                chunk_type="review_evidence",
                document="[Rated 4.5] Peaceful lighting and cozy seating for an anniversary.",
                cosine_distance=round(1.0 - sim, 4),
                cosine_similarity=sim,
                sentiment_bucket="positive",
                sentiment_source="dataset_review_rating",
                source_review_ids=[f"r_{rid}_1"],
            ),
            RetrievedChunk(
                chunk_id=f"rev_{rid}_2",
                chunk_type="review_evidence",
                document="[Rated 2.0] Slow service and noisy crowd on Saturday night.",
                cosine_distance=round(1.0 - sim + 0.05, 4),
                cosine_similarity=round(sim - 0.05, 4),
                sentiment_bucket="negative",
                sentiment_source="dataset_review_rating",
                source_review_ids=[f"r_{rid}_2"],
            ),
        ]
    return RestaurantRetrievalResult(
        restaurant_id=rid,
        restaurant_name=name,
        location=location,
        cuisine=cuisine,
        cost=cost,
        rating=rating,
        review_count=review_count,
        best_similarity=sim,
        matched_chunk_count=1 + len(review_chunks),
        has_sufficient_evidence=len(review_chunks) > 0,
        profile_chunks=[
            RetrievedChunk(
                chunk_id=f"prof_{rid}",
                chunk_type="restaurant_profile",
                document=f"Restaurant: {name}",
                cosine_distance=round(1.0 - sim, 4),
                cosine_similarity=sim,
            )
        ],
        review_chunks=review_chunks,
    )


class _MockRecService:
    """Returns a preset RecommendationResponse without calling Groq."""

    def __init__(self, response: RecommendationResponse) -> None:
        self._response = response

    def generate_recommendations(self, user_query, occasion, retrieval_response):
        return self._response


def test_valid_recommendation_vibe_dna_and_emotion_occasion() -> None:
    """Validates recommendations, attaches Emotion x Occasion, Vibe Truth, and Vibe DNA Card."""
    c0 = _make_candidate("rest_0", "Calm Bistro", sim=0.88, review_count=40)
    retrieval = RetrievalResponse(status="ok", query_used="quiet dinner", occasion="Anniversary", results=[c0])

    preset = RecommendationResponse(
        status="ok",
        user_query="quiet dinner",
        occasion="Anniversary",
        model_used="llama-3.1-8b-instant",
        recommendations=[
            RestaurantRecommendation(
                restaurant_id="rest_0",
                restaurant_name="Calm Bistro",
                match_reason="Cozy seating and peaceful lighting; table is available right now.",
                positive_evidence="Peaceful lighting and cozy seating.",
                negative_evidence=None,  # Deliberately omitted to test negative enforcement
                occasion_suitability="Fits anniversary preference.",
                evidence_confidence="medium",
                source_chunk_ids=["rev_rest_0_1", "wrong_chunk_from_other_rest"],
            )
        ],
    )

    svc = GuardedRecommendationService(recommendation_service=_MockRecService(preset))
    res = svc.recommend("quiet dinner", "Anniversary", retrieval)

    assert res.status == "ok"
    assert len(res.recommendations) == 1
    rec = res.recommendations[0]
    assert "[unverified claim removed]" in rec.match_reason
    assert rec.source_chunk_ids == ["rev_rest_0_1"]
    assert rec.negative_evidence is not None and "Slow service" in rec.negative_evidence
    assert rec.emotion_occasion is not None
    assert rec.emotion_occasion.signal_source == "ai_inferred_from_review_text"
    assert rec.vibe_truth is not None and rec.vibe_truth.has_conflict is True
    assert rec.vibe_dna is not None and rec.vibe_dna.restaurant_name == "Calm Bistro"
    assert rec.vibe_dna.review_count == 40


def test_rejects_unknown_duplicate_and_caps_at_three() -> None:
    """Rejects unknown/duplicate restaurant IDs, unsupported chunks, and caps at 3 recs."""
    candidates = [_make_candidate(f"rest_{i}", f"Place {i}", sim=0.9 - i * 0.05) for i in range(4)]
    retrieval = RetrievalResponse(status="ok", query_used="dinner", results=candidates)

    def _rec(rid: str, chunk_ids: list[str]) -> RestaurantRecommendation:
        return RestaurantRecommendation(
            restaurant_id=rid,
            restaurant_name="X",
            match_reason="Matches.",
            positive_evidence="Good.",
            negative_evidence="Wait time.",
            occasion_suitability="Unknown.",
            evidence_confidence="medium",
            source_chunk_ids=chunk_ids,
        )

    # Bypass RecommendationResponse max_length=3 on mock input via SimpleNamespace
    preset_ns = SimpleNamespace(
        status="ok",
        recommendations=[
            _rec("unknown_99", ["rev_rest_0_1"]),
            _rec("rest_0", ["rev_rest_0_1"]),
            _rec("rest_0", ["rev_rest_0_2"]),
            _rec("rest_1", ["rev_rest_1_1"]),
            _rec("rest_2", ["rev_rest_2_1"]),
            _rec("rest_3", ["rev_rest_3_1"]),
        ],
        insufficient_evidence_reason=None,
        model_used="llama-3.1-8b-instant",
        error_message=None,
    )

    svc = GuardedRecommendationService(recommendation_service=_MockRecService(preset_ns))
    res = svc.recommend("dinner", None, retrieval)
    assert len(res.recommendations) == 3
    assert [r.restaurant_id for r in res.recommendations] == ["rest_0", "rest_1", "rest_2"]
    assert any("unknown" in w.lower() for w in res.guardrail_warnings)
    assert any("duplicate" in w.lower() for w in res.guardrail_warnings)


def test_vibe_truth_detector_repeated_complaints() -> None:
    """Vibe Truth Detector flags repeated negative complaints across multiple review chunks."""
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            chunk_type="review_evidence",
            document="[Rated 4.5] Tasty pasta.",
            cosine_distance=0.1,
            cosine_similarity=0.9,
            sentiment_bucket="positive",
        ),
        RetrievedChunk(
            chunk_id="c2",
            chunk_type="review_evidence",
            document="[Rated 2.0] Very noisy and crowded hall.",
            cosine_distance=0.2,
            cosine_similarity=0.8,
            sentiment_bucket="negative",
        ),
        RetrievedChunk(
            chunk_id="c3",
            chunk_type="review_evidence",
            document="[Rated 1.5] Extremely loud music and noisy tables.",
            cosine_distance=0.25,
            cosine_similarity=0.75,
            sentiment_bucket="negative",
        ),
    ]
    cand = _make_candidate("rest_noisy", "Loud Spot", review_chunks=chunks)
    report = build_vibe_truth_report("quiet dinner", cand)
    assert report.has_conflict is True
    assert report.status == "conflict_detected"
    assert any("noisy / loud" in rc for rc in report.repeated_complaints)
    assert set(report.source_chunk_ids) == {"c1", "c2", "c3"}


def test_hidden_gems_requires_evidence_not_just_low_reviews() -> None:
    """Low review_count alone without review chunks does not qualify as a Hidden Gem."""
    no_ev = _make_candidate("rest_no_ev", "Empty Gem", sim=0.85, rating=4.5, review_count=3, review_chunks=[])
    valid_gem = _make_candidate("rest_gem", "Cozy Corner", sim=0.78, rating=4.3, review_count=6)

    assert select_hidden_gem([no_ev], recommended_ids=set()) is None
    gem = select_hidden_gem([no_ev, valid_gem], recommended_ids={"rest_top"})
    assert gem is not None
    assert gem.restaurant_id == "rest_gem"
    assert gem.review_count == 6
    assert "Limited review volume" in gem.limited_evidence_note


def test_vibe_rescue_and_missing_metadata() -> None:
    """Low similarity triggers Vibe Rescue; missing metadata remains None without fabrication."""
    weak_cand = _make_candidate(
        "rest_weak",
        "Sparse Diner",
        sim=0.22,
        rating=None,
        cost=None,
        location=None,
        cuisine=None,
        review_count=1,
    )
    retrieval = RetrievalResponse(status="low_similarity", query_used="underwater cafe", results=[weak_cand])

    svc = GuardedRecommendationService(
        recommendation_service=RecommendationService(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    )
    res = svc.recommend("underwater cafe", "Vacation / Trip", retrieval)
    assert res.status == "insufficient_evidence"
    assert res.recommendations == []
    assert res.vibe_rescue is not None
    assert res.vibe_rescue.triggered is True
    assert len(res.vibe_rescue.alternatives) == 1
    alt = res.vibe_rescue.alternatives[0]
    assert alt.rating is None
    assert alt.cost is None
    assert alt.location is None


def test_deterministic_fallback_when_groq_unavailable() -> None:
    """Missing Groq key triggers deterministic fallback with Vibe DNA and Vibe Truth."""
    c0 = _make_candidate("rest_0", "Fallback Kitchen", sim=0.82, rating=4.1, cost=600)
    retrieval = RetrievalResponse(status="ok", query_used="family dinner", occasion="Family outing", results=[c0])

    settings = Settings(_env_file=None, GROQ_API_KEY=None)
    svc = GuardedRecommendationService(
        recommendation_service=RecommendationService(settings=settings),
        settings=settings,
    )
    res = svc.recommend("family dinner", "Family outing", retrieval)
    assert res.status == "fallback"
    assert len(res.recommendations) == 1
    rec = res.recommendations[0]
    assert rec.restaurant_name == "Fallback Kitchen"
    assert rec.rating == 4.1
    assert rec.vibe_dna is not None
    assert rec.vibe_truth is not None
    assert rec.emotion_occasion is not None
