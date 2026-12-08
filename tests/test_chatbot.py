"""Tests for the interactive AI Restaurant Discovery Chatbot UI and API."""

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.recommendation import RecommendationResponse, RestaurantRecommendation
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run_node_chat_script(script: str) -> dict:
    app_js = (ROOT_DIR / "frontend" / "app.js").as_posix()
    full_script = f'const chat = require("{app_js}");\n{script}'
    proc = subprocess.run(
        ["node", "-e", full_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_chatbot_html_starts_closed_with_required_copy() -> None:
    """Chatbot panel starts hidden (never auto-opens) with welcome message, 4 cards, and Back/Start Over."""
    html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="chatbotToggleBtn"' in html
    assert 'data-tooltip="Need help? Ask VibeFinder"' in html
    assert 'class="chatbot-panel hidden" id="chatbotPanel"' in html
    assert 'aria-hidden="true"' in html
    assert "Hi! Welcome to VibeFinder! 👋" in html
    assert "I'm your AI restaurant assistant. What are you looking for today?" in html
    assert 'id="chatbotMainOptions"' in html
    assert "Occasions 🎉" in html
    assert "Explore by Mood ❤️" in html
    assert "Food &amp; Cuisine 🍽️" in html
    assert "Budget 💰" in html
    assert 'id="chatbotBackBtn"' in html
    assert 'id="chatbotResetBtn"' in html


def test_chatbot_occasions_flow_via_node() -> None:
    """Occasions flow collects occasion, party size, budget, and cuisine before search."""
    result = _run_node_chat_script(
        """
        let st = chat.createChatState();
        let r1 = chat.processChatChoice(st, "Occasions 🎉", ["North Indian", "Italian"]);
        let r2 = chat.processChatChoice(r1.state, "Birthday", ["North Indian", "Italian"]);
        let r3 = chat.processChatChoice(r2.state, "4–6 people", ["North Indian", "Italian"]);
        let r4 = chat.processChatChoice(r3.state, "Under ₹800", ["North Indian", "Italian"]);
        let r5 = chat.processChatChoice(r4.state, "North Indian", ["North Indian", "Italian"]);
        let payload = chat.buildChatRecommendPayload(r5.state);
        console.log(JSON.stringify({ r1, r2, r3, r4, r5, payload }));
        """
    )
    assert "Birthday" in result["r1"]["quickReplies"]
    assert "Anniversary" in result["r1"]["quickReplies"]
    assert "Date Night" in result["r1"]["quickReplies"]
    assert "Family Gathering" in result["r1"]["quickReplies"]
    assert "Friends Get-together" in result["r1"]["quickReplies"]
    assert "Valentine's Day" in result["r1"]["quickReplies"]

    assert "how many people" in result["r2"]["reply"].lower()
    assert "budget" in result["r3"]["reply"].lower()
    assert "cuisine" in result["r4"]["reply"].lower()
    assert result["r5"]["readyToSearch"] is True
    assert result["payload"]["occasion"] == "Birthday"
    assert result["payload"]["filters"] == {"cuisine": "North Indian", "max_cost": 800}


def test_chatbot_mood_flow_via_node() -> None:
    """Mood flow explains the experience and searches via Search Now."""
    result = _run_node_chat_script(
        """
        let st = chat.createChatState();
        let r1 = chat.processChatChoice(st, "Explore by Mood ❤️", ["North Indian", "Italian"]);
        let r2 = chat.processChatChoice(r1.state, "Cozy & Peaceful", ["North Indian", "Italian"]);
        let r3 = chat.processChatChoice(r2.state, "Search Now", ["North Indian", "Italian"]);
        let payload = chat.buildChatRecommendPayload(r3.state);
        console.log(JSON.stringify({ r1, r2, r3, payload }));
        """
    )
    assert "Cozy & Peaceful" in result["r1"]["quickReplies"]
    assert "Romantic & Elegant" in result["r1"]["quickReplies"]
    assert "calm ambience, comfortable seating and a relaxed atmosphere" in result["r2"]["reply"].lower()
    assert result["r3"]["readyToSearch"] is True
    assert result["payload"]["top_k"] == 3


def test_chatbot_food_cuisine_flow_via_node() -> None:
    """Food & Cuisine flow collects cuisine and budget, then builds recommend payload."""
    result = _run_node_chat_script(
        """
        let st = chat.createChatState();
        let r1 = chat.processChatChoice(st, "Food & Cuisine 🍽️", ["North Indian", "Italian", "Andhra"]);
        let r2 = chat.processChatChoice(r1.state, "Italian", ["North Indian", "Italian", "Andhra"]);
        let r3 = chat.processChatChoice(r2.state, "Under ₹1,200", ["North Indian", "Italian", "Andhra"]);
        let payload = chat.buildChatRecommendPayload(r3.state);
        console.log(JSON.stringify({ r1, r2, r3, payload }));
        """
    )
    assert "Italian" in result["r1"]["quickReplies"]
    assert "budget" in result["r2"]["reply"].lower()
    assert result["r3"]["readyToSearch"] is True
    assert result["payload"]["filters"] == {"cuisine": "Italian", "max_cost": 1200}


def test_chatbot_budget_flow_via_node() -> None:
    """Budget flow asks approximate budget, then cuisine, and builds recommend payload."""
    result = _run_node_chat_script(
        """
        let st = chat.createChatState();
        let r1 = chat.processChatChoice(st, "Budget 💰", ["North Indian", "Italian"]);
        let r2 = chat.processChatChoice(r1.state, "Under ₹500", ["North Indian", "Italian"]);
        let r3 = chat.processChatChoice(r2.state, "North Indian", ["North Indian", "Italian"]);
        let payload = chat.buildChatRecommendPayload(r3.state);
        console.log(JSON.stringify({ r1, r2, r3, payload }));
        """
    )
    assert "what is your approximate budget?" in result["r1"]["reply"].lower()
    assert "Under ₹500" in result["r1"]["quickReplies"]
    assert result["r3"]["readyToSearch"] is True
    assert result["payload"]["filters"] == {"cuisine": "North Indian", "max_cost": 500}


def _make_fake_app():
    app = create_app(settings=Settings(_env_file=None))

    class _FakeRetriever:
        def retrieve(self, query, occasion=None, filters=None, top_k=3, overfetch_k=50, min_similarity=0.35):
            return RetrievalResponse(
                status="ok",
                query_used=query,
                occasion=occasion,
                results=[
                    RestaurantRetrievalResult(
                        restaurant_id="r1",
                        restaurant_name="Quiet Bistro",
                        location="Banashankari",
                        best_similarity=0.88,
                        matched_chunk_count=1,
                        has_sufficient_evidence=True,
                        review_chunks=[
                            RetrievedChunk(
                                chunk_id="c1",
                                chunk_type="review_evidence",
                                document="Cozy candlelit tables.",
                                cosine_distance=0.12,
                                cosine_similarity=0.88,
                            )
                        ],
                    )
                ],
            )

    class _FakeGuardedService:
        def recommend(self, user_query, occasion, retrieval_response):
            return RecommendationResponse(
                status="ok",
                user_query=user_query,
                occasion=occasion,
                recommendations=[
                    RestaurantRecommendation(
                        restaurant_id="r1",
                        restaurant_name="Quiet Bistro",
                        rating=4.3,
                        cost=900,
                        location="Banashankari",
                        match_reason="Cozy candlelit tables suited for a birthday dinner.",
                        positive_evidence="Cozy candlelit tables.",
                        occasion_suitability="Aligned.",
                        evidence_confidence="medium",
                        source_chunk_ids=["c1"],
                    )
                ],
            )

    app.state.retriever = _FakeRetriever()
    app.state.guarded_service = _FakeGuardedService()
    return app


def test_chat_endpoint_help_and_mocked_recommendations() -> None:
    """POST /api/chat answers VibeFinder help questions and reuses retrieval + guardrails."""
    app = _make_fake_app()

    with TestClient(app) as client:
        res_help = client.post("/api/chat", json={"message": "How do I use VibeFinder?"})
        assert res_help.status_code == 200
        assert res_help.json()["status"] == "help"
        assert "Occasion Explorer" in res_help.json()["reply"]

        res_rec = client.post("/api/chat", json={"message": "Best quiet spot for a birthday dinner?"})
        assert res_rec.status_code == 200
        body = res_rec.json()
        assert body["status"] == "ok"
        assert "Quiet Bistro" in body["reply"]
        assert len(body["recommendations"]) == 1


def test_chatbot_recommend_payload_matches_api_recommend_schema() -> None:
    """POST /api/recommend accepts the payload generated by buildChatRecommendPayload."""
    flow = _run_node_chat_script(
        """
        let st = chat.createChatState();
        st = chat.processChatChoice(st, "Occasions 🎉", ["North Indian"]).state;
        st = chat.processChatChoice(st, "Birthday", ["North Indian"]).state;
        st = chat.processChatChoice(st, "4–6 people", ["North Indian"]).state;
        st = chat.processChatChoice(st, "Under ₹800", ["North Indian"]).state;
        st = chat.processChatChoice(st, "North Indian", ["North Indian"]).state;
        console.log(JSON.stringify(chat.buildChatRecommendPayload(st)));
        """
    )
    app = _make_fake_app()
    with TestClient(app) as client:
        res = client.post("/api/recommend", json=flow)
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["recommendations"][0]["restaurant_name"] == "Quiet Bistro"
