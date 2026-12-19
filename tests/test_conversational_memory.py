"""Multi-turn conversational memory, follow-up, and session isolation tests."""

from __future__ import annotations

from typing import List

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.services.agent_orchestrator import AgentOrchestrator
from app.services.location_intelligence import matches_requested_location
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievedChunk,
    RetrievalResponse,
)


class _StubRetriever:
    def __init__(self, restaurants: List[RestaurantRetrievalResult]) -> None:
        self._restaurants = restaurants

    def retrieve(self, query: str, filters=None, **kwargs) -> RetrievalResponse:
        matched = []
        for r in self._restaurants:
            if filters and getattr(filters, "location", None):
                if not matches_requested_location(
                    filters.location,
                    location=r.location,
                    address=r.address,
                    listed_in_city=r.listed_in_city,
                ):
                    continue
            matched.append(r)
        if not matched:
            return RetrievalResponse(status="no_matches", query_used=query, results=[], message="No matches")
        return RetrievalResponse(status="ok", query_used=query, total_candidates=len(matched), results=matched)


def _make_restaurant(
    rid: str,
    name: str,
    review: str,
    *,
    location: str = "Indiranagar, Bangalore",
    address: str = "100 Feet Road, Indiranagar, Bangalore",
    city: str = "Bangalore",
    rating: float = 4.3,
    cost: int = 700,
    cuisine: str = "North Indian",
    sim: float = 0.85,
) -> RestaurantRetrievalResult:
    chunk = RetrievedChunk(
        chunk_id=f"{rid}_rev_0",
        chunk_type="review_evidence",
        document=review,
        cosine_distance=round(1.0 - sim, 4),
        cosine_similarity=sim,
    )
    return RestaurantRetrievalResult(
        restaurant_id=rid,
        restaurant_name=name,
        location=location,
        address=address,
        listed_in_city=city,
        cuisine=cuisine,
        cost=cost,
        rating=rating,
        review_count=10,
        best_similarity=sim,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        profile_chunks=[],
        review_chunks=[chunk],
    )


def _setup_client() -> TestClient:
    dataset = [
        _make_restaurant(
            "r_hyg_1",
            "Spotless Bistro",
            "Very clean and hygienic kitchen, spotless tables, and great North Indian food.",
            cost=600,
            rating=4.5,
            sim=0.90,
        ),
        _make_restaurant(
            "r_hyg_2",
            "Sparkle Kitchen",
            "Super clean dining hall, hygienic food prep, and warm ambience.",
            cost=900,
            rating=4.3,
            sim=0.88,
        ),
        _make_restaurant(
            "r_hyg_3",
            "Neat & Nice Cafe",
            "Hygienic and tidy cafe with peaceful seating and fresh food.",
            cost=450,
            rating=4.1,
            sim=0.86,
        ),
        _make_restaurant(
            "r_hyg_4",
            "Pure Plate",
            "Clean and sanitary restaurant with quick service and good biryani.",
            cost=1200,
            rating=4.4,
            sim=0.84,
        ),
        _make_restaurant(
            "r_no_hyg",
            "Flavor Hub",
            "Tasty biryani and spicy curries, great portions.",
            cost=500,
            rating=4.2,
            sim=0.83,
        ),
        _make_restaurant(
            "r_mysore",
            "Mysore Royal",
            "Clean dining hall and delicious South Indian meals.",
            location="Gokulam, Mysore",
            address="Gokulam 2nd Stage, Mysore",
            city="Mysore",
            cuisine="South Indian",
            cost=550,
            rating=4.4,
            sim=0.87,
        ),
    ]
    retriever = _StubRetriever(dataset)
    app.state.settings = Settings()
    app.state.retriever = retriever
    app.state.agent_orchestrator = AgentOrchestrator(retriever=retriever, settings=app.state.settings)
    app.state.conversation_memory = None
    return TestClient(app)


def test_hygiene_search_then_recommend_top_3() -> None:
    client = _setup_client()
    cid = "sess_hygiene_001"
    r1 = client.post("/api/chat", json={"message": "Find restaurants with good hygiene.", "conversation_id": cid})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "ok"
    assert d1["conversation_id"] == cid
    assert all(rec["restaurant_name"] != "Flavor Hub" for rec in d1["recommendations"])

    r2 = client.post("/api/chat", json={"message": "Recommend top 3.", "conversation_id": cid})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "ok"
    assert len(d2["recommendations"]) == 3
    assert all(rec["restaurant_name"] != "Flavor Hub" for rec in d2["recommendations"])


def test_budget_search_then_show_more() -> None:
    client = _setup_client()
    cid = "sess_budget_more_002"
    r1 = client.post("/api/chat", json={"message": "Find restaurants under ₹1000 in Bangalore.", "conversation_id": cid})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "ok"
    first_ids = {rec["restaurant_id"] for rec in d1["recommendations"]}
    assert all(rec["cost"] <= 1000 for rec in d1["recommendations"])

    r2 = client.post("/api/chat", json={"message": "Show me more.", "conversation_id": cid})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "ok"
    second_ids = {rec["restaurant_id"] for rec in d2["recommendations"]}
    assert first_ids.isdisjoint(second_ids)
    assert all(rec["cost"] <= 1000 for rec in d2["recommendations"])


def test_bengaluru_search_change_budget_only_and_remove_budget() -> None:
    client = _setup_client()
    cid = "sess_blr_budget_003"
    r1 = client.post(
        "/api/chat",
        json={"message": "Find restaurants with good hygiene in Bengaluru under ₹1000.", "conversation_id": cid},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "ok"
    assert all(rec["cost"] <= 1000 for rec in d1["recommendations"])

    r2 = client.post("/api/chat", json={"message": "Show restaurants within ₹500.", "conversation_id": cid})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "ok"
    assert [rec["restaurant_name"] for rec in d2["recommendations"]] == ["Neat & Nice Cafe"]

    r3 = client.post("/api/chat", json={"message": "Remove the budget restriction.", "conversation_id": cid})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["status"] == "ok"
    assert any(rec["cost"] > 500 for rec in d3["recommendations"])


def test_details_and_cheapest_comparison_followups() -> None:
    client = _setup_client()
    cid = "sess_details_004"
    r1 = client.post("/api/chat", json={"message": "Find restaurants with good hygiene.", "conversation_id": cid})
    assert r1.status_code == 200
    recs = r1.json()["recommendations"]
    assert len(recs) >= 2

    r_detail = client.post(
        "/api/chat",
        json={"message": "Tell me more about the first restaurant.", "conversation_id": cid},
    )
    assert r_detail.status_code == 200
    assert recs[0]["restaurant_name"] in r_detail.json()["reply"]

    r_cheap = client.post("/api/chat", json={"message": "Which one is cheapest?", "conversation_id": cid})
    assert r_cheap.status_code == 200
    assert "Neat & Nice Cafe" in r_cheap.json()["reply"]


def test_tell_me_a_joke_then_yes_bro() -> None:
    client = _setup_client()
    cid = "sess_joke_005"
    r1 = client.post("/api/chat", json={"message": "Tell me a joke.", "conversation_id": cid})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "out_of_domain"
    assert d1["recommendations"] == []

    r2 = client.post("/api/chat", json={"message": "Yes bro.", "conversation_id": cid})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "out_of_domain"
    assert d2["reply"] != d1["reply"]
    assert "designed to help you discover restaurants" not in d2["reply"].lower()


def test_new_unrelated_search_does_not_carry_over_old_filters() -> None:
    client = _setup_client()
    cid = "sess_reset_006"
    r1 = client.post(
        "/api/chat",
        json={"message": "Find restaurants with good hygiene in Bengaluru under ₹500.", "conversation_id": cid},
    )
    assert r1.status_code == 200
    assert [rec["restaurant_name"] for rec in r1.json()["recommendations"]] == ["Neat & Nice Cafe"]

    # New unrelated search in Mysore with no budget restriction
    r2 = client.post(
        "/api/chat",
        json={"message": "Find South Indian restaurants in Mysore.", "conversation_id": cid},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "ok"
    assert [rec["restaurant_name"] for rec in d2["recommendations"]] == ["Mysore Royal"]


def test_two_separate_sessions_remain_isolated() -> None:
    client = _setup_client()
    r_a1 = client.post("/api/chat", json={"message": "Tell me a joke.", "conversation_id": "session_alpha_1"})
    r_b1 = client.post("/api/chat", json={"message": "Find restaurants with good hygiene.", "conversation_id": "session_beta_2"})
    assert r_a1.status_code == 200 and r_b1.status_code == 200

    # Session B asks for cheapest restaurant; Session A says "Yes bro" -> gets another joke, not Session B's restaurants
    r_a2 = client.post("/api/chat", json={"message": "Yes bro.", "conversation_id": "session_alpha_1"})
    r_b2 = client.post("/api/chat", json={"message": "Which one is cheapest?", "conversation_id": "session_beta_2"})
    assert r_a2.json()["status"] == "out_of_domain"
    assert r_a2.json()["recommendations"] == []
    assert "Neat & Nice Cafe" in r_b2.json()["reply"]


def test_missing_or_invalid_conversation_id_creates_safe_new_session() -> None:
    client = _setup_client()
    r_missing = client.post("/api/chat", json={"message": "Find restaurants with good hygiene."})
    assert r_missing.status_code == 200
    cid1 = r_missing.json()["conversation_id"]
    assert cid1 and cid1 != "default"

    r_invalid = client.post("/api/chat", json={"message": "Find restaurants with good hygiene.", "conversation_id": "bad id!!"})
    assert r_invalid.status_code == 200
    cid2 = r_invalid.json()["conversation_id"]
    assert cid2 and cid2 != "bad id!!" and cid2 != cid1


def test_comparison_best_out_of_three_and_compare_all_three() -> None:
    client = _setup_client()
    cid = "sess_cmp_001"
    r1 = client.post("/api/chat", json={"message": "Find restaurants with good hygiene.", "conversation_id": cid})
    assert r1.status_code == 200
    assert len(r1.json()["recommendations"]) == 3

    for q in ("Which one is best out of 3?", "Which one is best?", "Compare all three.", "Give me the ranking again."):
        res = client.post("/api/chat", json={"message": q, "conversation_id": cid})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert "1. Best overall:" in body["reply"]
        assert "2. Second-best:" in body["reply"]
        assert "3. Third-best:" in body["reply"]
        assert "Disadvantages / Negative evidence:" in body["reply"]
        assert "Recommendation:" in body["reply"]


def test_comparison_ambience_disadvantages_and_birthday_suitability() -> None:
    client = _setup_client()
    cid = "sess_cmp_002"
    r1 = client.post("/api/chat", json={"message": "Find restaurants with good hygiene.", "conversation_id": cid})
    assert r1.status_code == 200
    assert len(r1.json()["recommendations"]) == 3

    amb = client.post("/api/chat", json={"message": "Which has better ambience?", "conversation_id": cid})
    assert amb.status_code == 200
    assert amb.json()["status"] == "ok"
    assert "ambience" in amb.json()["reply"].lower()

    dis = client.post("/api/chat", json={"message": "Tell me the disadvantages of the first one.", "conversation_id": cid})
    assert dis.status_code == 200
    assert dis.json()["status"] == "ok"
    assert r1.json()["recommendations"][0]["restaurant_name"] in dis.json()["reply"]

    bday = client.post("/api/chat", json={"message": "Is the second one suitable for a birthday?", "conversation_id": cid})
    assert bday.status_code == 200
    assert bday.json()["status"] == "ok"
    assert r1.json()["recommendations"][1]["restaurant_name"] in bday.json()["reply"]
    assert "no birthday-specific review evidence" in bday.json()["reply"].lower()


def test_comparison_without_previous_results_prompts_search_instead_of_ood() -> None:
    client = _setup_client()
    res = client.post("/api/chat", json={"message": "Which one is best out of 3?", "conversation_id": "sess_empty_cmp"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "clarify"
    assert body["recommendations"] == []
    assert "search for restaurants first" in body["reply"].lower()
