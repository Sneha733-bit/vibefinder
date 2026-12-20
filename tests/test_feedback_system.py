"""Tests for the VibeFinder User Feedback System (API, SQLite persistence, Admin Auth, UI)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.feedback_service import FeedbackRepository

ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_client(tmp_path: Path, admin_key: str = "test-admin-secret") -> tuple[TestClient, Path]:
    db_file = tmp_path / "test_feedback.db"
    settings = Settings(
        _env_file=None,
        GROQ_API_KEY=None,
        FEEDBACK_DB_PATH=str(db_file),
        FEEDBACK_ADMIN_KEY=admin_key,
    )
    app = create_app(settings=settings)
    app.state.feedback_db_path = db_file
    return TestClient(app), db_file


def test_feedback_submission_and_sqlite_persistence(tmp_path: Path) -> None:
    client, db_file = _make_client(tmp_path)
    payload = {
        "name": "Sneha",
        "overall_rating": 5,
        "usability_rating": 4,
        "recommendation_rating": 5,
        "most_liked_feature": "Vibe Truth Detector",
        "would_recommend": True,
        "comments": "Loved the evidence-backed dining recommendations!",
    }
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "saved"
    assert body["feedback_id"] >= 1
    assert body["created_at"]
    assert body["message"] == "Thank you for helping us improve VibeFinder!"
    assert db_file.exists()

    # Verify durable persistence across a fresh repository instance
    repo = FeedbackRepository(db_path=db_file)
    summary = repo.get_admin_summary()
    assert summary.total_submissions == 1
    assert summary.avg_overall_rating == 5.0
    assert summary.avg_usability_rating == 4.0
    assert summary.avg_recommendation_rating == 5.0
    assert summary.most_liked_feature == "Vibe Truth Detector"
    assert summary.submissions[0].name == "Sneha"
    assert summary.submissions[0].would_recommend is True


def test_feedback_validation_rejects_invalid_ratings_and_missing_fields(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)

    # Empty payload
    r_empty = client.post("/api/feedback", json={})
    assert r_empty.status_code == 422

    # Rating out of bounds (0 and 6)
    r_low = client.post(
        "/api/feedback",
        json={
            "overall_rating": 0,
            "usability_rating": 4,
            "recommendation_rating": 5,
            "most_liked_feature": "Hidden Gems",
            "would_recommend": True,
        },
    )
    assert r_low.status_code == 422

    r_high = client.post(
        "/api/feedback",
        json={
            "overall_rating": 4,
            "usability_rating": 6,
            "recommendation_rating": 5,
            "most_liked_feature": "Hidden Gems",
            "would_recommend": True,
        },
    )
    assert r_high.status_code == 422

    # Invalid feature name
    r_feat = client.post(
        "/api/feedback",
        json={
            "overall_rating": 4,
            "usability_rating": 4,
            "recommendation_rating": 4,
            "most_liked_feature": "Nonexistent Feature",
            "would_recommend": False,
        },
    )
    assert r_feat.status_code == 422


def test_feedback_backend_error_handling(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)

    class _BrokenRepo:
        def save_feedback(self, payload):
            raise RuntimeError("simulated sqlite disk error")

    client.app.state.feedback_repo = _BrokenRepo()
    res = client.post(
        "/api/feedback",
        json={
            "overall_rating": 5,
            "usability_rating": 5,
            "recommendation_rating": 5,
            "most_liked_feature": "AI Chatbot",
            "would_recommend": True,
        },
    )
    assert res.status_code == 500
    assert "simulated sqlite disk error" not in res.text


def test_feedback_admin_authentication_and_analytics(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path, admin_key="my-secret-key-99")

    # Submit two responses
    client.post(
        "/api/feedback",
        json={
            "overall_rating": 5,
            "usability_rating": 5,
            "recommendation_rating": 4,
            "most_liked_feature": "AI Chatbot",
            "would_recommend": True,
            "comments": "Great chatbot!",
        },
    )
    client.post(
        "/api/feedback",
        json={
            "name": "Shrejal",
            "overall_rating": 3,
            "usability_rating": 4,
            "recommendation_rating": 4,
            "most_liked_feature": "AI Chatbot",
            "would_recommend": False,
            "comments": "Add more cities.",
        },
    )

    # Unauthenticated / wrong key -> 401
    assert client.get("/api/feedback/admin/summary").status_code == 401
    assert client.get("/api/feedback/admin/summary", headers={"X-Admin-Key": "wrong"}).status_code == 401

    # Admin HTML page itself never leaks feedback data or admin secret
    page = client.get("/admin/feedback")
    assert page.status_code == 200
    assert "my-secret-key-99" not in page.text
    assert "Great chatbot!" not in page.text

    # Authorized via X-Admin-Key
    ok = client.get("/api/feedback/admin/summary", headers={"X-Admin-Key": "my-secret-key-99"})
    assert ok.status_code == 200
    data = ok.json()
    assert data["total_submissions"] == 2
    assert data["avg_overall_rating"] == 4.0
    assert data["avg_usability_rating"] == 4.5
    assert data["avg_recommendation_rating"] == 4.0
    assert data["most_liked_feature"] == "AI Chatbot"
    assert data["recommend_yes_percent"] == 50.0
    assert len(data["submissions"]) == 2


def test_feedback_ui_markup_and_responsive_styles() -> None:
    html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (ROOT_DIR / "frontend" / "styles.css").read_text(encoding="utf-8")

    assert 'id="navFeedbackLink"' in html
    assert 'href="#feedback"' in html
    assert "nav-feedback-icon" not in html
    assert "Help Us Make VibeFinder Better" in html
    assert "Your experience matters. Share your thoughts and help us improve." in html
    assert 'id="feedbackForm"' in html
    assert 'id="feedbackNameInput"' in html
    assert 'data-rating-field="overall_rating"' in html
    assert 'data-rating-field="usability_rating"' in html
    assert 'data-rating-field="recommendation_rating"' in html
    for feat in (
        "Vibe Truth Detector",
        "Hidden Gems",
        "Vibe Rescue",
        "Emotion × Occasion Intelligence",
        "AI Chatbot",
        "Other",
    ):
        assert feat in html
    assert "Thank you for helping us improve VibeFinder!" in html
    assert "@media (max-width: 768px)" in css
    assert ".feedback-ratings-grid" in css
