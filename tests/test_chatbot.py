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
    assert 'data-tooltip="Chat with VibeFinder"' in html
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
                                document="Cozy candlelit tables, great for a quiet birthday celebration.",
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


def test_chat_endpoint_friendly_greetings_and_restaurant_followup() -> None:
    """Standalone greetings get warm varied replies; restaurant queries still hit retrieval."""
    app = _make_fake_app()

    with TestClient(app) as client:
        hi_1 = client.post("/api/chat", json={"message": "Hi"})
        hi_2 = client.post("/api/chat", json={"message": "Hey"})
        hello = client.post("/api/chat", json={"message": "Hello!"})
        morning = client.post("/api/chat", json={"message": "Good morning"})
        how_are_you = client.post("/api/chat", json={"message": "How are you?"})

        for res in (hi_1, hi_2, hello, morning, how_are_you):
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "greeting"
            assert data["recommendations"] == []
            assert "Occasion Explorer" not in data["reply"]

        assert hi_1.json()["reply"] != hi_2.json()["reply"]
        assert "good morning" in morning.json()["reply"].lower()

        rec_with_greeting = client.post(
            "/api/chat",
            json={"message": "Hi, find a quiet spot for a birthday dinner?"},
        )
        assert rec_with_greeting.status_code == 200
        rec_body = rec_with_greeting.json()
        assert rec_body["status"] == "ok"
        assert "Quiet Bistro" in rec_body["reply"]
        assert len(rec_body["recommendations"]) == 1
        rec_item = rec_body["recommendations"][0]
        assert rec_item["positive_evidence"] == "Cozy candlelit tables, great for a quiet birthday celebration."
        assert "source_chunk_ids" not in rec_item


def test_chatbot_google_maps_url_requires_verified_address() -> None:
    """buildGoogleMapsUrl encodes name + verified address, and returns null when address is missing."""
    result = _run_node_chat_script(
        """
        const withAddr = chat.buildGoogleMapsUrl({
          restaurant_name: "Jalsa",
          address: "942, 21st Main Road, Banashankari"
        });
        const withoutAddr = chat.buildGoogleMapsUrl({
          restaurant_name: "Mystery Place",
          address: null,
          location: null
        });
        console.log(JSON.stringify({ withAddr, withoutAddr }));
        """
    )
    assert result["withAddr"].startswith(
        "https://www.google.com/maps/search/?api=1&query=Jalsa%2C+"
    )
    assert "Banashankari" in result["withAddr"]
    assert result["withoutAddr"] is None


def test_chatbot_no_matches_found_ui_and_api_empty_result() -> None:
    """No-matches state renders VibeFinder icon + No Matches Found card and API returns empty recs."""
    markup = _run_node_chat_script(
        """
        console.log(JSON.stringify({ html: chat.buildChatNoResultsMarkup() }));
        """
    )["html"]
    assert "vibefinder-logo.svg" in markup
    assert "No Matches Found" in markup
    assert "We couldn't find a restaurant matching your preferences right now." in markup
    assert "Try adjusting your search to discover more options." in markup

    app = create_app(settings=Settings(_env_file=None))

    class _EmptyRetriever:
        def retrieve(self, query, occasion=None, filters=None, top_k=3, overfetch_k=50, min_similarity=0.35):
            return RetrievalResponse(status="insufficient_evidence", query_used=query, occasion=occasion, results=[])

    class _EmptyGuardedService:
        def recommend(self, user_query, occasion, retrieval_response):
            return RecommendationResponse(
                status="insufficient_evidence",
                user_query=user_query,
                occasion=occasion,
                recommendations=[],
                insufficient_evidence_reason="No matching restaurants found.",
            )

    app.state.retriever = _EmptyRetriever()
    app.state.guarded_service = _EmptyGuardedService()

    with TestClient(app) as client:
        res = client.post("/api/chat", json={"message": "Martian space sushi under 10 rupees"})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "insufficient_evidence"
        assert body["recommendations"] == []

        ood_chat = client.post("/api/chat", json={"message": "What is the capital of France?"})
        assert ood_chat.status_code == 200
        ood_body = ood_chat.json()
        assert ood_body["status"] == "out_of_domain"
        assert "restaurant" in ood_body["reply"].lower()
        assert ood_body["recommendations"] == []

        ood_rec = client.post("/api/recommend", json={"query": "What is the capital of France?"})
        assert ood_rec.status_code == 200
        ood_rec_body = ood_rec.json()
        assert ood_rec_body["recommendations"] == []
        assert ood_rec_body["vibe_rescue"] is None


def test_vibe_rescue_deduplicates_strips_chunk_ids_and_hides_when_empty() -> None:
    """build_vibe_rescue removes duplicate restaurants, strips [chunk_id], and sets triggered=False when empty."""
    from app.services.guardrails import build_vibe_rescue

    dup1 = RestaurantRetrievalResult(
        restaurant_id="r1",
        restaurant_name="Same Cafe",
        location="Indiranagar",
        best_similarity=0.30,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id="daa966e9e56f87c",
                chunk_type="review_evidence",
                document="Warm lighting and great coffee.",
                sentiment_bucket="positive",
                cosine_distance=0.70,
                cosine_similarity=0.30,
            )
        ],
    )
    dup2 = dup1.model_copy(update={"restaurant_id": "r2", "best_similarity": 0.25})
    rescue = build_vibe_rescue(
        RetrievalResponse(status="low_similarity", query_used="quiet cafe", results=[dup1, dup2]),
        reason="Partial match.",
    )
    assert rescue.triggered is True
    assert len(rescue.alternatives) == 1
    assert rescue.alternatives[0].positive_evidence == "Warm lighting and great coffee."
    assert "[daa966e9e56f87c]" not in (rescue.alternatives[0].positive_evidence or "")

    empty_rescue = build_vibe_rescue(
        RetrievalResponse(status="no_results", query_used="quiet cafe", results=[]),
        reason="No matches.",
    )
    assert empty_rescue.triggered is False
    assert empty_rescue.alternatives == []


def test_branch_dedup_mojibake_repair_and_summary_truncation() -> None:
    """Duplicate branches are collapsed, different branches kept, mojibake/IDs cleaned, and long text summarized."""
    from app.services.guardrails import (
        GuardedRecommendationService,
        build_deterministic_fallback,
        fix_mojibake,
        sanitize_user_facing_text,
    )

    assert fix_mojibake("CafÃ© â€™s special â‚¹500") in (
        "Café 's special ₹500",
        "Café ’s special ₹500",
    )
    cleaned = sanitize_user_facing_text("[1f0d433ceb1bb165] Great cafÃ© ambiance â€™til late!")
    assert cleaned in ("Great café ambiance 'til late!", "Great café ambiance ’til late!")
    assert "[1f0d433ceb1bb165]" not in cleaned

    b1 = RestaurantRetrievalResult(
        restaurant_id="r_a1",
        restaurant_name="Onesta",
        location="Koramangala",
        best_similarity=0.85,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id="1f0d433ceb1bb165",
                chunk_type="review_evidence",
                document="[1f0d433ceb1bb165] Great pizza and cosy seating.",
                sentiment_bucket="positive",
                cosine_distance=0.15,
                cosine_similarity=0.85,
            )
        ],
    )
    b1_dup = b1.model_copy(update={"restaurant_id": "r_a2", "best_similarity": 0.80})
    b2_diff_branch = b1.model_copy(
        update={"restaurant_id": "r_b1", "location": "Indiranagar", "best_similarity": 0.78}
    )

    fallback = build_deterministic_fallback(
        user_query="cozy pizza",
        occasion=None,
        retrieval_response=RetrievalResponse(
            status="ok",
            query_used="cozy pizza",
            results=[b1, b1_dup, b2_diff_branch],
        ),
        error_message="Fallback",
    )
    assert [(r.restaurant_name, r.location) for r in fallback.recommendations] == [
        ("Onesta", "Koramangala"),
        ("Onesta", "Indiranagar"),
    ]
    assert "[1f0d433ceb1bb165]" not in fallback.recommendations[0].positive_evidence

    fe = _run_node_chat_script(
        """
        const cleaned = chat.cleanEvidenceText("[1f0d433ceb1bb165] Cozy â€™tis ₹500");
        const longSummary = chat.summarizeEvidenceText("word ".repeat(60), 120);
        console.log(JSON.stringify({ cleaned, longSummary }));
        """
    )
    assert fe["cleaned"] == "Cozy 'tis ₹500"
    assert len(fe["longSummary"]) <= 122 and fe["longSummary"].endswith("…")

    html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "No Perfect Match Found" in html
    assert "We couldn't find a restaurant that closely matches your preferences." in html
