"""Phase 0 tests: application initialization, /health, config, and error handling."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_app_initialization() -> None:
    """App factory initializes FastAPI with expected metadata and routes."""
    settings = Settings(_env_file=None)
    application = create_app(settings=settings)

    assert isinstance(application, FastAPI)
    assert application.title == "VibeFinder"
    assert application.state.settings.DATASET_ID == "ManikaSaini/zomato-restaurant-recommendation"
    assert application.state.settings.DATASET_SPLIT == "train"
    assert "/health" in application.openapi()["paths"]


def test_health_endpoint_defaults() -> None:
    """GET /health returns 200 and structured status payload."""
    settings = Settings(_env_file=None)
    application = create_app(settings=settings)

    with TestClient(application) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "VibeFinder"
    assert body["environment"] == "development"
    assert body["dataset_id"] == "ManikaSaini/zomato-restaurant-recommendation"
    assert body["dataset_split"] == "train"
    assert body["groq_configured"] is False


def test_config_loads_environment_overrides(monkeypatch) -> None:
    """Settings reads environment variables cleanly when provided."""
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_123")
    monkeypatch.setenv("DATASET_ID", "ManikaSaini/zomato-restaurant-recommendation")
    monkeypatch.setenv("DATASET_SPLIT", "train")

    settings = Settings(_env_file=None)

    assert settings.APP_ENV == "production"
    assert settings.is_groq_configured is True

    application = create_app(settings=settings)
    with TestClient(application) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["environment"] == "production"
    assert body["groq_configured"] is True
    assert "gsk_test_key_123" not in response.text


def test_missing_and_placeholder_optional_env_vars(monkeypatch) -> None:
    """Missing or placeholder GROQ_API_KEY does not crash startup or /health."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    settings_missing = Settings(_env_file=None)
    assert settings_missing.GROQ_API_KEY is None
    assert settings_missing.is_groq_configured is False

    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    settings_placeholder = Settings(_env_file=None)
    assert settings_placeholder.is_groq_configured is False


def test_not_found_returns_structured_error_response() -> None:
    """Unknown routes return structured ErrorResponse JSON."""
    application = create_app(settings=Settings(_env_file=None))
    with TestClient(application) as client:
        response = client.get("/nonexistent-endpoint")

    assert response.status_code == 404
    body = response.json()
    assert body["status"] == "error"
    assert body["error_code"] == "HTTP_404"
    assert "detail" in body
