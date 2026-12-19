"""Phase 8 tests: FastAPI static frontend, /api/filters, /api/recommend, and UI integrity."""

from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.recommendation import (
    EmotionOccasionSignal,
    RecommendationResponse,
    RestaurantRecommendation,
    VibeDNACard,
    VibeTruthReport,
)
from app.services.retrieval_service import (
    CollectionNotFoundError,
    FilterValidationError,
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)


def _create_temp_sqlite(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE restaurants (
            restaurant_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            canonical_url TEXT,
            address TEXT,
            location TEXT,
            listed_in_city TEXT,
            listed_in_type TEXT,
            rest_type TEXT,
            cuisines TEXT,
            dish_liked TEXT,
            approx_cost_raw TEXT,
            approx_cost_num INTEGER,
            rate_raw TEXT,
            rate_num REAL,
            votes INTEGER,
            online_order TEXT,
            book_table TEXT,
            review_count INTEGER DEFAULT 0
        );
        INSERT INTO restaurants (restaurant_id, name, location, cuisines, approx_cost_num, rate_num)
        VALUES ('r1', 'Quiet Bistro', 'Banashankari', 'North Indian, Cafe', 800, 4.2),
               ('r2', 'Garden Roof', 'Indiranagar', 'Continental, Italian', 1400, 4.4);
        """
    )
    conn.commit()
    conn.close()


def test_frontend_routes_and_assets_served() -> None:
    """GET / serves index.html and all static CSS/JS/images return HTTP 200."""
    app = create_app(settings=Settings(_env_file=None))
    with TestClient(app) as client:
        res_home = client.get("/")
        assert res_home.status_code == 200
        html = res_home.text
        for occasion in (
            "Birthday",
            "Anniversary",
            "Vacation / Trip",
            "Family outing",
            "Friends&#39; meetup" if "Friends&#39; meetup" in html else "Friends' meetup",
            "Date night",
            "Casual dining",
            "Business meeting",
            "Other / Custom",
        ):
            assert occasion in html
        assert "GROQ_API_KEY" not in html

        for asset_path in (
            "/static/styles.css",
            "/static/app.js",
            "/static/assets/hero-dining.jpg",
            "/static/assets/romantic-dinner.jpg",
            "/static/assets/family-dining.jpg",
            "/static/assets/friends-cafe.jpg",
            "/static/assets/rooftop-lounge.jpg",
            "/static/assets/vibefinder-logo.svg",
        ):
            res_asset = client.get(asset_path)
            assert res_asset.status_code == 200, f"Asset missing: {asset_path}"

        css_text = client.get("/static/styles.css").text
        assert ".brand-logo-img" in css_text
        assert "object-fit: contain;" in css_text


def test_api_filters_reads_sqlite_read_only(tmp_path: Path) -> None:
    """GET /api/filters returns distinct locations, cuisines, and cost bounds from SQLite."""
    db_path = tmp_path / "test_filters.db"
    _create_temp_sqlite(db_path)

    app = create_app(settings=Settings(_env_file=None))
    app.state.sqlite_db_path = str(db_path)

    with TestClient(app) as client:
        res = client.get("/api/filters")

    assert res.status_code == 200
    body = res.json()
    assert body["locations"] == ["Banashankari", "Indiranagar"]
    assert "North Indian" in body["cuisines"]
    assert body["min_cost"] == 800
    assert body["max_cost"] == 1400


def test_api_recommend_mocked_pipeline_and_errors() -> None:
    """POST /api/recommend returns mocked guarded recommendations and handles 422/503 cleanly."""
    app = create_app(settings=Settings(_env_file=None))

    class _FakeRetriever:
        def retrieve(self, query, occasion=None, filters=None, top_k=5, overfetch_k=60, min_similarity=0.35):
            if query == "trigger_503":
                raise CollectionNotFoundError("Missing collection")
            if query == "trigger_422":
                raise FilterValidationError("Invalid filter")
            return RetrievalResponse(
                status="ok",
                query_used=query,
                occasion=occasion,
                results=[
                    RestaurantRetrievalResult(
                        restaurant_id="r1",
                        restaurant_name="Quiet Bistro",
                        best_similarity=0.88,
                        matched_chunk_count=1,
                        has_sufficient_evidence=True,
                        review_chunks=[
                            RetrievedChunk(
                                chunk_id="c1",
                                chunk_type="review_evidence",
                                document="Cozy seating.",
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
                model_used="llama-3.1-8b-instant",
                recommendations=[
                    RestaurantRecommendation(
                        restaurant_id="r1",
                        restaurant_name="Quiet Bistro",
                        rating=4.2,
                        cost=800,
                        cuisine="North Indian, Cafe",
                        location="Banashankari",
                        match_reason="Calm lighting and peaceful atmosphere.",
                        positive_evidence="Reviewers highlight cozy seating.",
                        negative_evidence="Slightly slow service on weekends.",
                        occasion_suitability="Aligned with Anniversary preference.",
                        evidence_confidence="medium",
                        source_chunk_ids=["c1"],
                        emotion_occasion=EmotionOccasionSignal(
                            occasion=occasion,
                            extracted_themes=["peaceful / quiet"],
                            suitability_status="aligned",
                            explanation="AI-inferred from review text.",
                        ),
                        vibe_truth=VibeTruthReport(
                            has_conflict=True,
                            status="conflict_detected",
                            conflict_summary="Positive ambience with occasional slow service.",
                            source_chunk_ids=["c1"],
                        ),
                        vibe_dna=VibeDNACard(
                            restaurant_name="Quiet Bistro",
                            cuisine="North Indian, Cafe",
                            location="Banashankari",
                            cost=800,
                            dataset_rating=4.2,
                            review_count=12,
                            main_experience_themes=["peaceful / quiet"],
                            positive_evidence_summary="Cozy seating.",
                            negative_evidence_summary="Slow weekend service.",
                            occasion_compatibility="Aligned.",
                            evidence_confidence="medium",
                            source_chunk_ids=["c1"],
                        ),
                    )
                ],
            )

    app.state.retriever = _FakeRetriever()
    app.state.guarded_service = _FakeGuardedService()

    with TestClient(app) as client:
        res_ok = client.post(
            "/api/recommend",
            json={"query": "peaceful dinner", "occasion": "Anniversary", "filters": {"max_cost": 1000}},
        )
        assert res_ok.status_code == 200
        data = res_ok.json()
        assert data["status"] == "ok"
        assert len(data["recommendations"]) == 1
        assert data["recommendations"][0]["vibe_dna"]["restaurant_name"] == "Quiet Bistro"

        res_422_pydantic = client.post("/api/recommend", json={"query": "dinner", "filters": {"max_cost": -50}})
        assert res_422_pydantic.status_code == 422

        res_503 = client.post("/api/recommend", json={"query": "trigger_503", "occasion": "Casual dining"})
        assert res_503.status_code == 503


def test_intro_landing_overlay_present_without_duplicating_app() -> None:
    """Minimal cinematic 5s brand intro has emblem, VIBEFINDER letters, Skip Intro, and no clutter."""
    html = (Path(__file__).resolve().parent.parent / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="introOverlay"' in html
    assert 'id="introEmblem"' in html
    assert 'id="skipIntroBtn"' in html
    assert "Skip Intro" in html
    assert 'aria-label="VIBEFINDER"' in html
    assert "intro-light-sweep" in html
    assert 'id="exploreIntroBtn"' not in html
    assert html.count('id="chatbotToggleBtn"') == 1
    assert html.count('id="searchForm"') == 1
