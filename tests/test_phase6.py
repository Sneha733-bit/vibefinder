"""Phase 6 tests: Groq recommendation generation, validation, guardrails, and error handling.

Uses mocked SemanticRetriever outputs and mocked Groq responses—no live API calls,
no model downloads, and no interaction with the active Phase 4 ChromaDB collection.
"""

import json
from types import SimpleNamespace

from app.config import Settings
from app.models.recommendation import VALID_OCCASIONS
from app.services.recommendation_service import RecommendationService
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)


def _mock_retrieval(count: int = 2) -> RetrievalResponse:
    results = []
    for i in range(count):
        rid = f"rest_{i}"
        results.append(
            RestaurantRetrievalResult(
                restaurant_id=rid,
                restaurant_name=f"Vibe Place {i}",
                location="Banashankari",
                cuisine="North Indian, Cafe",
                cost=800 + i * 200,
                rating=4.2 - i * 0.1,
                review_count=5,
                best_similarity=0.88 - i * 0.05,
                matched_chunk_count=2,
                has_sufficient_evidence=True,
                profile_chunks=[
                    RetrievedChunk(
                        chunk_id=f"c_prof_{i}",
                        chunk_type="restaurant_profile",
                        document=f"Restaurant: Vibe Place {i}\nLocation: Banashankari",
                        cosine_distance=0.12,
                        cosine_similarity=0.88,
                    )
                ],
                review_chunks=[
                    RetrievedChunk(
                        chunk_id=f"c_rev_{i}",
                        chunk_type="review_evidence",
                        document="[Rated 4.5] Calm lighting and cozy seating. [Rated 2.0] Slow service on weekends.",
                        cosine_distance=0.15,
                        cosine_similarity=0.85,
                        sentiment_bucket="positive,negative",
                        sentiment_source="dataset_review_rating",
                        source_review_ids=[f"r_{i}_1", f"r_{i}_2"],
                    )
                ],
            )
        )
    return RetrievalResponse(
        status="ok",
        query_used="peaceful dinner",
        occasion="Anniversary",
        total_candidates=count,
        results=results,
    )


class _FakeGroqClient:
    """Mock Groq client supporting configurable responses or exceptions."""

    def __init__(self, content: str | None = None, exc: Exception | None = None) -> None:
        self._content = content
        self._exc = exc
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))]
        )


def test_valid_groq_recommendations_and_metadata_overwrite() -> None:
    """Validates <=3 recommendations, overwrites facts from retrieval, and preserves chunk IDs."""
    assert len(VALID_OCCASIONS) == 9
    retrieval = _mock_retrieval(count=4)

    llm_json = {
        "recommendations": [
            {
                "restaurant_id": "rest_0",
                "restaurant_name": "HALLUCINATED NAME",
                "rating": 5.0,
                "cost": 100,
                "match_reason": "Matches peaceful dinner request.",
                "positive_evidence": "Reviewers mention calm lighting and cozy seating.",
                "negative_evidence": "Some note slow service on weekends.",
                "occasion_suitability": "Reviews suggest a calm setting suitable for an anniversary, though anniversaries are not explicitly mentioned.",
                "evidence_confidence": "medium",
                "source_chunk_ids": ["c_rev_0", "invented_chunk_999"],
            },
            {
                "restaurant_id": "hallucinated_rest_999",
                "match_reason": "Should be rejected.",
                "positive_evidence": "None",
                "negative_evidence": None,
                "occasion_suitability": "None",
                "evidence_confidence": "low",
                "source_chunk_ids": [],
            },
            {
                "restaurant_id": "rest_1",
                "match_reason": "Also fits.",
                "positive_evidence": "Cozy seating.",
                "negative_evidence": "Slow service on weekends.",
                "occasion_suitability": "Limited occasion evidence.",
                "evidence_confidence": "low",
                "source_chunk_ids": ["c_rev_1"],
            },
            {
                "restaurant_id": "rest_2",
                "match_reason": "Third option.",
                "positive_evidence": "Good atmosphere.",
                "negative_evidence": None,
                "occasion_suitability": "Limited evidence.",
                "evidence_confidence": "low",
                "source_chunk_ids": ["c_rev_2"],
            },
            {
                "restaurant_id": "rest_3",
                "match_reason": "Fourth option should be capped.",
                "positive_evidence": "Good atmosphere.",
                "negative_evidence": None,
                "occasion_suitability": "Limited evidence.",
                "evidence_confidence": "low",
                "source_chunk_ids": ["c_rev_3"],
            },
        ],
        "insufficient_evidence_reason": None,
    }

    fake_client = _FakeGroqClient(content=json.dumps(llm_json))
    settings = Settings(_env_file=None, GROQ_API_KEY="gsk_test_fake", GROQ_MODEL="llama-3.1-8b-instant")
    service = RecommendationService(settings=settings, groq_client=fake_client)

    resp = service.generate_recommendations("peaceful dinner", "Anniversary", retrieval)
    assert resp.status == "ok"
    assert resp.model_used == "llama-3.1-8b-instant"
    assert len(resp.recommendations) == 3
    ids = [r.restaurant_id for r in resp.recommendations]
    assert ids == ["rest_0", "rest_1", "rest_2"]
    assert "hallucinated_rest_999" not in ids

    first = resp.recommendations[0]
    assert first.restaurant_name == "Vibe Place 0"
    assert first.rating == 4.2
    assert first.cost == 800
    assert first.source_chunk_ids == ["c_rev_0"]

    # Verify prompt wraps untrusted user query & retrieved candidates in delimiters
    sent_messages = fake_client.calls[0]["messages"]
    assert "UNTRUSTED DATA" in sent_messages[0]["content"]
    assert "<user_query>peaceful dinner</user_query>" in sent_messages[1]["content"]
    assert "<retrieved_candidates>" in sent_messages[1]["content"]


def test_empty_retrieval_and_missing_api_key() -> None:
    """Empty retrieval returns insufficient_evidence; missing key returns safe fallback."""
    empty_ret = RetrievalResponse(status="no_matches", query_used="quiet", results=[], message="No matches.")
    settings_no_key = Settings(_env_file=None, GROQ_API_KEY=None)
    service = RecommendationService(settings=settings_no_key)

    res_empty = service.generate_recommendations("quiet", "Date night", empty_ret)
    assert res_empty.status == "insufficient_evidence"
    assert res_empty.recommendations == []

    res_no_key = service.generate_recommendations("quiet", "Date night", _mock_retrieval(1))
    assert res_no_key.status == "fallback"
    assert res_no_key.recommendations == []
    assert "missing" in (res_no_key.error_message or "").lower()


def test_groq_error_and_malformed_json_handling() -> None:
    """Handles 401, 429 rate limit, timeout, 404 model unavailable, and invalid JSON safely."""
    retrieval = _mock_retrieval(1)
    settings = Settings(_env_file=None, GROQ_API_KEY="gsk_secret_should_not_leak")

    class _StatusErr(Exception):
        def __init__(self, code: int, msg: str) -> None:
            super().__init__(msg)
            self.status_code = code

    for code, expected_word in [
        (401, "authentication"),
        (429, "rate limit"),
        (404, "unavailable"),
    ]:
        svc = RecommendationService(settings=settings, groq_client=_FakeGroqClient(exc=_StatusErr(code, "err")))
        res = svc.generate_recommendations("quiet", "Birthday", retrieval)
        assert res.status == "fallback"
        assert res.recommendations == []
        assert expected_word in (res.error_message or "").lower()
        assert "gsk_secret_should_not_leak" not in (res.error_message or "")

    # Timeout
    svc_timeout = RecommendationService(settings=settings, groq_client=_FakeGroqClient(exc=TimeoutError("timed out")))
    res_to = svc_timeout.generate_recommendations("quiet", "Casual dining", retrieval)
    assert res_to.status == "fallback"
    assert "timed out" in (res_to.error_message or "").lower()

    # Malformed JSON
    svc_bad_json = RecommendationService(settings=settings, groq_client=_FakeGroqClient(content="{not valid json"))
    res_bad = svc_bad_json.generate_recommendations("quiet", "Business meeting", retrieval)
    assert res_bad.status == "error"
    assert res_bad.recommendations == []
