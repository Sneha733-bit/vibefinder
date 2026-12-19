"""Regression tests for location normalization, negative review intelligence, hygiene gating, and distinct no-match messages."""

from __future__ import annotations

import os
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import List

import pytest

from app.config import Settings
from app.models.agentic import AgenticRecommendRequest
from app.services.agent_orchestrator import AgentOrchestrator
from app.services.location_intelligence import (
    extract_location_intent,
    matches_requested_location,
    normalize_city_alias,
)
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievedChunk,
    RetrievalResponse,
    SemanticRetriever,
)


class _StubRetriever:
    """In-memory stub retriever returning deterministic RestaurantRetrievalResult items."""

    def __init__(self, restaurants: List[RestaurantRetrievalResult], status: str = "ok") -> None:
        self._restaurants = restaurants
        self._status = status

    def retrieve(self, query: str, filters=None, **kwargs) -> RetrievalResponse:
        if not self._restaurants or self._status != "ok":
            return RetrievalResponse(status=self._status, query_used=query, results=[], message="No matches")
        filtered = []
        for r in self._restaurants:
            if filters and getattr(filters, "location", None):
                if not matches_requested_location(
                    filters.location,
                    location=r.location,
                    address=r.address,
                    listed_in_city=r.listed_in_city,
                ):
                    continue
            filtered.append(r)
        if not filtered:
            return RetrievalResponse(status="no_matches", query_used=query, results=[], message="No matches")
        return RetrievalResponse(status="ok", query_used=query, total_candidates=len(filtered), results=filtered)


def _make_restaurant(
    rid: str,
    name: str,
    reviews: List[str],
    *,
    location: str = "Indiranagar, Bangalore",
    address: str = "100 Feet Road, Indiranagar, Bangalore",
    city: str = "Bangalore",
    rating: float = 4.1,
    cost: int = 700,
    cuisine: str = "North Indian",
    sim: float = 0.82,
) -> RestaurantRetrievalResult:
    chunks = [
        RetrievedChunk(
            chunk_id=f"{rid}_rev_{idx}",
            chunk_type="review_evidence",
            document=txt,
            cosine_distance=round(1.0 - sim, 4),
            cosine_similarity=sim,
        )
        for idx, txt in enumerate(reviews)
    ]
    return RestaurantRetrievalResult(
        restaurant_id=rid,
        restaurant_name=name,
        location=location,
        address=address,
        listed_in_city=city,
        cuisine=cuisine,
        cost=cost,
        rating=rating,
        review_count=len(reviews),
        best_similarity=sim,
        matched_chunk_count=len(chunks),
        has_sufficient_evidence=True,
        profile_chunks=[],
        review_chunks=chunks,
    )


def _make_orchestrator(restaurants: List[RestaurantRetrievalResult]) -> AgentOrchestrator:
    settings = Settings()
    retriever = _StubRetriever(restaurants)
    return AgentOrchestrator(retriever=retriever, settings=settings)


def test_city_alias_normalization() -> None:
    assert normalize_city_alias("Bengaluru") == "Bangalore"
    assert normalize_city_alias("Bangalore city") == "Bangalore"
    assert normalize_city_alias("  bengaluru city ") == "Bangalore"
    assert extract_location_intent("Find a restaurant in Bengaluru.") == "Bangalore"
    assert extract_location_intent("Find a restaurant in Bangalore.") == "Bangalore"
    assert extract_location_intent("Find a restaurant in Chennai.") == "Chennai"


def test_unavailable_city_returns_exact_strict_message() -> None:
    restaurants = [
        _make_restaurant(
            "r_blr",
            "Foody's Land",
            ["Great North Indian food and warm ambience."],
            location="Koramangala, Bangalore",
            address="Koramangala 4th Block, Bangalore",
        )
    ]
    orch = _make_orchestrator(restaurants)
    resp = orch.run(AgenticRecommendRequest(query="Find a restaurant in Chennai."))
    assert resp.status == "no_matches"
    assert resp.restaurants == []
    assert (
        resp.message
        == "I couldn't find restaurants in Chennai in our current dataset. "
        "I don't want to recommend restaurants from a different city. Please try a supported location."
    )


def test_negative_review_ranking_and_aspect_explanation() -> None:
    restaurants = [
        _make_restaurant(
            "r_good",
            "Hotel Fine",
            [
                "Food is outstanding and delicious. Great atmosphere and friendly staff.",
                "Service was slightly slow on Sunday evening.",
            ],
            rating=4.9,
        ),
        _make_restaurant(
            "r_bad",
            "Rude Diner",
            [
                "Worst experience ever. Service was terribly slow and the waiter was rude. Food was cold and stale.",
                "Overpriced for the quality and dirty tables everywhere.",
            ],
            rating=2.4,
        ),
    ]
    orch = _make_orchestrator(restaurants)
    resp = orch.run(AgenticRecommendRequest(query="Suggest restaurants with negative reviews."))
    assert resp.status == "success"
    assert resp.restaurants[0].name == "Rude Diner"
    assert "Evidence sentiment: Negative" in resp.restaurants[0].explanation
    assert resp.restaurants[0].negative_findings
    assert "Service" in resp.restaurants[0].aspect_assessments.get("negative_aspects", "")


def test_poor_service_query_filters_for_service_complaints() -> None:
    restaurants = [
        _make_restaurant(
            "r_food_only",
            "Spice Spot",
            ["Food was a bit bland and overpriced, though the waiter was polite and service was quick."],
            rating=3.2,
        ),
        _make_restaurant(
            "r_srv_bad",
            "Slow Bistro",
            ["Extremely poor service. Rude staff and 50 minute delay for starters."],
            rating=2.8,
        ),
    ]
    orch = _make_orchestrator(restaurants)
    resp = orch.run(AgenticRecommendRequest(query="Find restaurants with poor service."))
    assert resp.status == "success"
    assert len(resp.restaurants) == 1
    assert resp.restaurants[0].name == "Slow Bistro"
    assert "Service" in resp.restaurants[0].aspect_assessments.get("negative_aspects", "")


def test_hygiene_query_requires_verified_cleanliness_evidence() -> None:
    # Only food-only reviews without cleanliness evidence -> distinct no_matches message
    food_only = [
        _make_restaurant(
            "r_no_hyg",
            "Tasty Bites",
            ["Delicious biryani and generous portions at a good price."],
            rating=4.3,
        )
    ]
    orch_none = _make_orchestrator(food_only)
    res_none = orch_none.run(AgenticRecommendRequest(query="Find restaurants with good hygiene."))
    assert res_none.status == "no_matches"
    assert res_none.message == "Hygiene and cleanliness could not be verified from available customer reviews."

    # Dirty restaurant must be excluded even if cleanliness is mentioned; clean restaurant passes
    mixed_hyg = [
        _make_restaurant(
            "r_dirty",
            "Rat Trap Cafe",
            ["Rats were running around and tables were dirty and unhygienic."],
            rating=3.8,
        ),
        _make_restaurant(
            "r_clean",
            "Spotless Kitchen",
            ["Spotless dining area, very clean and hygienic kitchen, and tasty food."],
            rating=4.5,
        ),
    ]
    orch_clean = _make_orchestrator(mixed_hyg)
    res_clean = orch_clean.run(AgenticRecommendRequest(query="Find restaurants with good hygiene."))
    assert res_clean.status == "success"
    assert [r.name for r in res_clean.restaurants] == ["Spotless Kitchen"]


def test_negative_review_never_placed_in_positive_findings() -> None:
    restaurants = [
        _make_restaurant(
            "r_rats",
            "Caveat Bistro",
            ["Lovely place to hangout. Rats were running around so be a bit careful. Otherwise food was decent."],
            rating=4.0,
        )
    ]
    orch = _make_orchestrator(restaurants)
    resp = orch.run(AgenticRecommendRequest(query="Suggest restaurants with negative reviews."))
    assert resp.status == "success"
    r = resp.restaurants[0]
    assert not any("rats" in p.lower() for p in r.positive_findings)
    assert any("rats" in n.lower() for n in r.negative_findings)


def test_budget_and_birthday_in_bengaluru() -> None:
    restaurants = [
        _make_restaurant(
            "r_bday",
            "Celebration Terrace",
            ["Celebrated my birthday here! Great cake cutting, friendly staff, and North Indian food."],
            cost=900,
            rating=4.4,
        ),
        _make_restaurant(
            "r_expensive",
            "Luxury Palace",
            ["Great birthday celebration venue with live music."],
            cost=2500,
            rating=4.6,
        ),
    ]
    orch = _make_orchestrator(restaurants)
    resp = orch.run(AgenticRecommendRequest(query="Find a birthday restaurant under ₹1000 in Bengaluru."))
    assert resp.status == "success"
    assert [r.name for r in resp.restaurants] == ["Celebration Terrace"]
    assert resp.restaurants[0].cost <= 1000


def test_mixed_and_positive_review_queries() -> None:
    restaurants = [
        _make_restaurant(
            "r_pos",
            "Pure Bliss",
            ["Amazing food, wonderful ambience, and prompt service."],
            rating=4.6,
        ),
        _make_restaurant(
            "r_mix",
            "Mixed Grill",
            ["Beautiful ambience and tasty starters, but service was slow and bill felt overpriced."],
            rating=3.6,
        ),
    ]
    orch = _make_orchestrator(restaurants)
    pos_resp = orch.run(AgenticRecommendRequest(query="Find restaurants with positive reviews."))
    assert pos_resp.status == "success"
    assert pos_resp.restaurants[0].name == "Pure Bliss"

    mix_resp = orch.run(AgenticRecommendRequest(query="Find restaurants with mixed reviews."))
    assert mix_resp.status == "success"
    names = [r.name for r in mix_resp.restaurants]
    assert "Mixed Grill" in names


def test_agent_timeout_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    restaurants = [
        _make_restaurant(
            "r_ok",
            "Steady Kitchen",
            ["Good North Indian food and calm ambience."],
            rating=4.2,
        )
    ]
    orch = _make_orchestrator(restaurants)

    def _boom(*args, **kwargs):
        raise FuturesTimeoutError("simulated timeout")

    monkeypatch.setattr(orch.food_agent, "analyze", _boom)
    resp = orch.run(AgenticRecommendRequest(query="Find a restaurant in Bangalore."))
    assert resp.status == "success"
    assert resp.restaurants[0].name == "Steady Kitchen"


@pytest.mark.skipif(
    not Path("data/vector_store").exists(),
    reason="Real ChromaDB vector store not present",
)
def test_real_chromadb_bengaluru_and_bangalore_equivalence() -> None:
    settings = Settings()
    retriever = SemanticRetriever()
    orch = AgentOrchestrator(retriever=retriever, settings=settings)
    res_blr = orch.run(AgenticRecommendRequest(query="Find a restaurant in Bengaluru.", top_k=3))
    res_bang = orch.run(AgenticRecommendRequest(query="Find a restaurant in Bangalore.", top_k=3))
    res_chennai = orch.run(AgenticRecommendRequest(query="Find a restaurant in Chennai.", top_k=3))

    assert res_blr.status == "success" and len(res_blr.restaurants) > 0
    assert res_bang.status == "success" and len(res_bang.restaurants) > 0
    assert res_chennai.status == "no_matches"
    assert res_chennai.restaurants == []
    assert "Chennai" in (res_chennai.message or "")
