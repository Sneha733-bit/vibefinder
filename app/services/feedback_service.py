"""Persistent SQLite storage and analytics for VibeFinder user feedback."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

ALLOWED_FEATURES = (
    "Vibe Truth Detector",
    "Hidden Gems",
    "Vibe Rescue",
    "Emotion × Occasion Intelligence",
    "AI Chatbot",
    "Other",
)


class FeedbackCreateRequest(BaseModel):
    """Validated payload for POST /api/feedback."""

    name: Optional[str] = Field(default=None, max_length=80)
    overall_rating: int = Field(..., ge=1, le=5)
    usability_rating: int = Field(..., ge=1, le=5)
    recommendation_rating: int = Field(..., ge=1, le=5)
    most_liked_feature: Literal[
        "Vibe Truth Detector",
        "Hidden Gems",
        "Vibe Rescue",
        "Emotion × Occasion Intelligence",
        "AI Chatbot",
        "Other",
    ]
    would_recommend: bool
    comments: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("name", "comments", mode="before")
    @classmethod
    def _clean_optional_text(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        cleaned = " ".join(str(v).strip().split())
        return cleaned or None


class FeedbackCreateResponse(BaseModel):
    """Confirmation returned after feedback is durably saved."""

    status: Literal["saved"] = "saved"
    feedback_id: int
    created_at: str
    message: str = "Thank you for helping us improve VibeFinder!"


class FeedbackSubmissionItem(BaseModel):
    """Single stored feedback entry for admin review."""

    id: int
    name: Optional[str] = None
    overall_rating: int
    usability_rating: int
    recommendation_rating: int
    most_liked_feature: str
    would_recommend: bool
    comments: Optional[str] = None
    created_at: str


class FeedbackAdminSummary(BaseModel):
    """Aggregated analytics and individual submissions for the admin dashboard."""

    total_submissions: int
    avg_overall_rating: Optional[float] = None
    avg_usability_rating: Optional[float] = None
    avg_recommendation_rating: Optional[float] = None
    recommend_yes_percent: Optional[float] = None
    most_liked_feature: Optional[str] = None
    feature_counts: Dict[str, int] = Field(default_factory=dict)
    submissions: List[FeedbackSubmissionItem] = Field(default_factory=list)


class FeedbackRepository:
    """Thread-safe SQLite repository storing feedback in a dedicated DB file."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    overall_rating INTEGER NOT NULL CHECK(overall_rating BETWEEN 1 AND 5),
                    usability_rating INTEGER NOT NULL CHECK(usability_rating BETWEEN 1 AND 5),
                    recommendation_rating INTEGER NOT NULL CHECK(recommendation_rating BETWEEN 1 AND 5),
                    most_liked_feature TEXT NOT NULL,
                    would_recommend INTEGER NOT NULL CHECK(would_recommend IN (0, 1)),
                    comments TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_feedback(self, payload: FeedbackCreateRequest) -> FeedbackCreateResponse:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback_submissions (
                    name,
                    overall_rating,
                    usability_rating,
                    recommendation_rating,
                    most_liked_feature,
                    would_recommend,
                    comments,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.name,
                    payload.overall_rating,
                    payload.usability_rating,
                    payload.recommendation_rating,
                    payload.most_liked_feature,
                    1 if payload.would_recommend else 0,
                    payload.comments,
                    created_at,
                ),
            )
            conn.commit()
            fid = int(cur.lastrowid or 0)
        return FeedbackCreateResponse(feedback_id=fid, created_at=created_at)

    def get_admin_summary(self) -> FeedbackAdminSummary:
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    AVG(overall_rating) AS avg_overall,
                    AVG(usability_rating) AS avg_usability,
                    AVG(recommendation_rating) AS avg_rec,
                    AVG(would_recommend) AS avg_yes
                FROM feedback_submissions
                """
            ).fetchone()

            feat_rows = conn.execute(
                """
                SELECT most_liked_feature, COUNT(*) AS cnt
                FROM feedback_submissions
                GROUP BY most_liked_feature
                ORDER BY cnt DESC, most_liked_feature ASC
                """
            ).fetchall()

            rows = conn.execute(
                """
                SELECT
                    id, name, overall_rating, usability_rating, recommendation_rating,
                    most_liked_feature, would_recommend, comments, created_at
                FROM feedback_submissions
                ORDER BY id DESC
                LIMIT 200
                """
            ).fetchall()

        total = int(agg["total"] or 0)
        feature_counts = {str(r["most_liked_feature"]): int(r["cnt"]) for r in feat_rows}
        top_feature = str(feat_rows[0]["most_liked_feature"]) if feat_rows else None

        submissions = [
            FeedbackSubmissionItem(
                id=int(r["id"]),
                name=r["name"],
                overall_rating=int(r["overall_rating"]),
                usability_rating=int(r["usability_rating"]),
                recommendation_rating=int(r["recommendation_rating"]),
                most_liked_feature=str(r["most_liked_feature"]),
                would_recommend=bool(r["would_recommend"]),
                comments=r["comments"],
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

        return FeedbackAdminSummary(
            total_submissions=total,
            avg_overall_rating=round(float(agg["avg_overall"]), 2) if agg["avg_overall"] is not None else None,
            avg_usability_rating=round(float(agg["avg_usability"]), 2) if agg["avg_usability"] is not None else None,
            avg_recommendation_rating=round(float(agg["avg_rec"]), 2) if agg["avg_rec"] is not None else None,
            recommend_yes_percent=round(float(agg["avg_yes"]) * 100.0, 1) if agg["avg_yes"] is not None else None,
            most_liked_feature=top_feature,
            feature_counts=feature_counts,
            submissions=submissions,
        )
