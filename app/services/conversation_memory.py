"""Per-session short-term conversational memory and context management."""

from __future__ import annotations

import re
import threading
import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.services.cache import BoundedTTLCache

_VALID_CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,64}$")


class ConversationTurn(BaseModel):
    """Single user or assistant turn in a session."""

    role: Literal["user", "assistant"]
    text: str
    intent: Optional[str] = None
    turn_type: Optional[str] = None


class ConversationSession(BaseModel):
    """Isolated short-term conversational memory for one user session."""

    conversation_id: str
    turns: List[ConversationTurn] = Field(default_factory=list)
    summary: Optional[str] = None
    active_intent: Optional[str] = None
    active_query: Optional[str] = None
    active_filters: Dict[str, Any] = Field(default_factory=dict)
    last_recommendations: List[Dict[str, Any]] = Field(default_factory=list)
    shown_restaurant_ids: List[str] = Field(default_factory=list)
    pending_followup: Optional[str] = None
    joke_index: int = 0


def validate_or_create_conversation_id(raw_id: Optional[str]) -> tuple[str, bool]:
    """Validate an incoming conversation/session ID or safely generate a new one.

    Returns ``(conversation_id, is_new_session)``.
    """
    if raw_id and isinstance(raw_id, str):
        candidate = raw_id.strip()
        if _VALID_CONVERSATION_ID_RE.match(candidate) and candidate.lower() != "default":
            return candidate, False
    return f"vf_{uuid.uuid4().hex[:16]}", True


class ConversationMemoryStore:
    """Thread-safe per-app-instance store for isolated conversation sessions."""

    def __init__(
        self,
        max_sessions: int = 512,
        ttl_seconds: float = 3600.0,
        max_recent_turns: int = 10,
    ) -> None:
        self._cache = BoundedTTLCache(max_entries=max_sessions, ttl_seconds=ttl_seconds)
        self._lock = threading.Lock()
        self._max_recent_turns = max_recent_turns

    def get_or_create(self, raw_id: Optional[str]) -> ConversationSession:
        """Return existing session for a valid ID, or create a new isolated session."""
        cid, forced_new = validate_or_create_conversation_id(raw_id)
        with self._lock:
            if not forced_new:
                existing = self._cache.get(cid)
                if existing is not None:
                    return existing
            session = ConversationSession(conversation_id=cid)
            self._cache.set(cid, session)
            return session

    def get(self, conversation_id: str) -> Optional[ConversationSession]:
        with self._lock:
            return self._cache.get(conversation_id)

    def save(self, session: ConversationSession) -> None:
        """Persist updated session and compact older turns into summary if needed."""
        with self._lock:
            self._compact_turns(session)
            self._cache.set(session.conversation_id, session)

    def reset_search_context(self, session: ConversationSession) -> None:
        """Clear stale search intent/filters when starting a genuinely new search."""
        session.active_query = None
        session.active_filters = {}
        session.last_recommendations = []
        session.shown_restaurant_ids = []
        session.pending_followup = None

    def append_turn(
        self,
        session: ConversationSession,
        role: Literal["user", "assistant"],
        text: str,
        *,
        intent: Optional[str] = None,
        turn_type: Optional[str] = None,
    ) -> None:
        clean_text = " ".join((text or "").strip().split())
        if not clean_text:
            return
        session.turns.append(
            ConversationTurn(
                role=role,
                text=clean_text[:400],
                intent=intent,
                turn_type=turn_type,
            )
        )
        self._compact_turns(session)
        with self._lock:
            self._cache.set(session.conversation_id, session)

    def to_coordinator_context(self, session: ConversationSession) -> Dict[str, Any]:
        """Build a compact context dict for CoordinatorAgent and AgentOrchestrator."""
        return {
            "conversation_id": session.conversation_id,
            "summary": session.summary,
            "recent_turns": [
                {"role": t.role, "text": t.text, "turn_type": t.turn_type}
                for t in session.turns[-6:]
            ],
            "active_intent": session.active_intent,
            "active_query": session.active_query,
            "active_filters": dict(session.active_filters),
            "last_recommendations": session.last_recommendations[:5],
            "shown_restaurant_ids": list(session.shown_restaurant_ids[-20:]),
            "pending_followup": session.pending_followup,
        }

    def _compact_turns(self, session: ConversationSession) -> None:
        if len(session.turns) <= self._max_recent_turns:
            return
        overflow = session.turns[: len(session.turns) - self._max_recent_turns]
        session.turns = session.turns[-self._max_recent_turns :]
        snippets = [f"{t.role}: {t.text[:90]}" for t in overflow[-4:]]
        summary_addition = " | ".join(snippets)
        if session.summary:
            combined = f"{session.summary} | {summary_addition}"
            session.summary = combined[-500:]
        else:
            session.summary = summary_addition[:500]
