"""Tests for VibeFinder's 8-language Multilingual AI Experience."""

import json
from pathlib import Path
import subprocess

from fastapi.testclient import TestClient

from app.agents.coordinator import CoordinatorAgent
from app.config import Settings
from app.main import create_app
from app.models.agentic import AgenticRecommendRequest
from app.models.recommendation import RecommendationResponse, RestaurantRecommendation
from app.services.agent_orchestrator import AgentOrchestrator
from app.services.i18n import (
    BACKEND_MESSAGES,
    SUPPORTED_LANGUAGES,
    normalize_language,
    translate_query_to_english_for_retrieval,
)
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run_node(script: str) -> dict:
    proc = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_language_selector_html_and_native_scripts() -> None:
    """Header includes clean language dropdown with all 8 languages in native script."""
    html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="languageSelect"' in html
    assert '<script src="/static/i18n.js?v=1"></script>' in html
    for code, meta in SUPPORTED_LANGUAGES.items():
        assert f'value="{code}"' in html
        assert meta["native_name"] in html


def test_all_eight_frontend_dictionaries_complete() -> None:
    """Every supported language in frontend/i18n.js has all required keys and safe fallback."""
    i18n_path = (ROOT_DIR / "frontend" / "i18n.js").as_posix()
    res = _run_node(
        f"""
        const i18n = require("{i18n_path}");
        const baseKeys = Object.keys(i18n.TRANSLATIONS.en);
        const missing = {{}};
        for (const lang of i18n.SUPPORTED_LANGUAGES) {{
          const dict = i18n.TRANSLATIONS[lang.code] || {{}};
          const m = baseKeys.filter((k) => !dict[k]);
          if (m.length) missing[lang.code] = m;
        }}
        console.log(JSON.stringify({{
          langCount: i18n.SUPPORTED_LANGUAGES.length,
          missing,
          invalidFallback: i18n.normalizeLanguage("xx-YY"),
          knTitle: i18n.t("kn", "hero_title_line1")
        }}));
        """
    )
    assert res["langCount"] == 8
    assert res["missing"] == {}
    assert res["invalidFallback"] == "en"
    assert res["knTitle"] != "Find the Place."


def test_frontend_language_persistence_and_payload_propagation() -> None:
    """applyLanguage persists vibefinder_language in localStorage and attaches it to payloads."""
    app_js = (ROOT_DIR / "frontend" / "app.js").as_posix()
    res = _run_node(
        f"""
        const store = {{}};
        global.localStorage = {{
          getItem: (k) => store[k] || null,
          setItem: (k, v) => {{ store[k] = String(v); }},
        }};
        const app = require("{app_js}");
        const chosen = app.applyLanguage("hi", true);
        const fallback = app.applyLanguage("invalid_code", false);
        app.applyLanguage("ta", true);
        const st = app.createChatState();
        const payload = app.buildChatRecommendPayload(st);
        const noMatchHtml = app.buildChatNoResultsMarkup("kn");
        console.log(JSON.stringify({{ chosen, fallback, stored: store.vibefinder_language, payloadLang: payload.language, noMatchHtml }}));
        """
    )
    assert res["chosen"] == "hi"
    assert res["fallback"] == "en"
    assert res["stored"] == "ta"
    assert res["payloadLang"] == "ta"
    assert "ಹೊಂದಾಣಿಕೆಗಳು ಕಂಡುಬಂದಿಲ್ಲ" in res["noMatchHtml"]


def test_backend_i18n_lexicon_and_coordinator_multilingual_queries() -> None:
    """Coordinator understands Kannada, Hindi, and Tamil restaurant queries and greetings."""
    assert set(SUPPORTED_LANGUAGES.keys()) == {"en", "kn", "hi", "ta", "te", "ml", "mr", "bn"}
    assert set(BACKEND_MESSAGES.keys()) == set(SUPPORTED_LANGUAGES.keys())
    assert normalize_language("invalid") == "en"
    assert normalize_language("kn-IN") == "kn"

    coord = CoordinatorAgent()
    for lang, query in (
        ("kn", "ಒಳ್ಳೆಯ ಊಟ ಮತ್ತು ಸುಂದರವಾದ ವಾತಾವರಣ ಇರುವ ರೆಸ್ಟೋರೆಂಟ್ ಹುಡುಕಿ."),
        ("hi", "अच्छे खाने और सुंदर माहौल वाला रेस्टोरेंट खोजें।"),
        ("ta", "நல்ல உணவும் அழகான சூழலும் உள்ள உணவகத்தைக் கண்டுபிடிக்கவும்."),
    ):
        plan = coord.create_plan(query, language=lang)
        assert plan.language == lang
        assert plan.is_out_of_domain is False
        assert plan.is_greeting is False
        assert "restaurant" in plan.retrieval_query.lower()

    kn_greet = coord.create_plan("ನಮಸ್ಕಾರ", language="kn")
    assert kn_greet.is_greeting is True
    assert "ನಮಸ್ಕಾರ" in (kn_greet.greeting_reply or "")


def test_agent_orchestrator_propagates_language_to_all_agents() -> None:
    """AgentOrchestrator propagates language across all 7 agents and falls back safely."""
    r1 = RestaurantRetrievalResult(
        restaurant_id="r1",
        restaurant_name="Spice Garden",
        location="Indiranagar",
        cuisine="South Indian",
        cost=800,
        rating=4.4,
        best_similarity=0.88,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id="c1",
                chunk_type="review_evidence",
                document="Delicious food, cozy ambience, attentive service, and great value for money.",
                sentiment_bucket="positive",
                cosine_distance=0.12,
                cosine_similarity=0.88,
            )
        ],
    )

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[r1])

    orch = AgentOrchestrator(
        retriever=_FakeRetriever(),  # type: ignore[arg-type]
        settings=Settings(_env_file=None, GROQ_API_KEY=None),
    )

    resp_kn = orch.run(
        AgenticRecommendRequest(
            query="ಒಳ್ಳೆಯ ಊಟ ಮತ್ತು ಸುಂದರವಾದ ವಾತಾವರಣ ಇರುವ ರೆಸ್ಟೋರೆಂಟ್ ಹುಡುಕಿ.",
            language="kn",
        )
    )
    assert resp_kn.status == "success"
    assert resp_kn.language == "kn"
    assert resp_kn.restaurants[0].name == "Spice Garden"
    assert "ಅಂಕ" in resp_kn.restaurants[0].explanation

    resp_invalid = orch.run(AgenticRecommendRequest(query="good food", language="xx"))
    assert resp_invalid.status == "success"
    assert resp_invalid.language == "en"


def test_multilingual_endpoints_recommend_chat_and_agentic() -> None:
    """/api/recommend, /api/chat, and /api/agentic/recommend handle language & backward compatibility."""
    r1 = RestaurantRetrievalResult(
        restaurant_id="r1",
        restaurant_name="Darbar Bistro",
        location="Koramangala",
        cuisine="North Indian",
        cost=900,
        rating=4.2,
        best_similarity=0.85,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id="c1",
                chunk_type="review_evidence",
                document="Delicious food and pleasant ambience.",
                sentiment_bucket="positive",
                cosine_distance=0.15,
                cosine_similarity=0.85,
            )
        ],
    )

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[r1])

    class _FakeGuardedService:
        def recommend(self, user_query, occasion, retrieval_response, language="en"):
            return RecommendationResponse(
                status="ok",
                user_query=user_query,
                occasion=occasion,
                recommendations=[
                    RestaurantRecommendation(
                        restaurant_id="r1",
                        restaurant_name="Darbar Bistro",
                        rating=4.2,
                        cost=900,
                        location="Koramangala",
                        match_reason=f"Matched in {language}",
                        positive_evidence="Delicious food and pleasant ambience.",
                        occasion_suitability="Aligned.",
                        evidence_confidence="medium",
                        source_chunk_ids=["c1"],
                    )
                ],
            )

    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    app.state.retriever = _FakeRetriever()
    app.state.guarded_service = _FakeGuardedService()

    with TestClient(app) as client:
        # Backward compatible request without language
        rec_default = client.post("/api/recommend", json={"query": "cozy dinner"})
        assert rec_default.status_code == 200
        assert rec_default.json()["recommendations"][0]["match_reason"] == "Matched in en"

        # Hindi recommendation request
        rec_hi = client.post(
            "/api/recommend",
            json={"query": "अच्छे खाने और सुंदर माहौल वाला रेस्टोरेंट खोजें।", "language": "hi"},
        )
        assert rec_hi.status_code == 200
        assert rec_hi.json()["recommendations"][0]["match_reason"] == "Matched in hi"

        # Tamil chat greeting & OOD
        chat_ta_greet = client.post("/api/chat", json={"message": "வணக்கம்", "language": "ta"})
        assert chat_ta_greet.status_code == 200
        assert chat_ta_greet.json()["status"] == "greeting"
        assert chat_ta_greet.json()["language"] == "ta"

        chat_hi_ood = client.post(
            "/api/chat",
            json={"message": "What is the capital of France?", "language": "hi"},
        )
        assert chat_hi_ood.status_code == 200
        assert chat_hi_ood.json()["status"] == "out_of_domain"
        assert "रेस्टोरेंट" in chat_hi_ood.json()["reply"]

        # Agentic endpoint in Bengali
        ag_bn = client.post(
            "/api/agentic/recommend",
            json={"query": "good food and ambience", "language": "bn"},
        )
        assert ag_bn.status_code == 200
        assert ag_bn.json()["language"] == "bn"
