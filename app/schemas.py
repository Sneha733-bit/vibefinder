"""Shared Pydantic response schemas for VibeFinder."""

from typing import Any, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Structured health check response."""

    status: str
    app_name: str
    version: str
    environment: str
    dataset_id: str
    dataset_split: str
    groq_configured: bool
    public_base_url: Optional[str] = None


class ErrorResponse(BaseModel):
    """Structured API error response."""

    status: str = "error"
    error_code: str
    detail: str
    errors: Optional[Any] = None
