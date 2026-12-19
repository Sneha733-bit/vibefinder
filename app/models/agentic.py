"""Structured Pydantic schemas for the Multi-Agent Review Intelligence System."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.services.retrieval_service import RetrievalFilters


class AgenticRecommendRequest(BaseModel):
    """Request payload for POST /api/agentic/recommend."""

    query: str = Field(default="", max_length=500)
    occasion: Optional[str] = Field(default=None, max_length=100)
    filters: Optional[RetrievalFilters] = None
    top_k: int = Field(default=3, ge=1, le=5)
    priorities: Optional[Dict[str, float]] = None
    language: str = Field(default="en", max_length=16)
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    exclude_restaurant_ids: List[str] = Field(default_factory=list)
    min_rating: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    conversation_context: Optional[Dict[str, Any]] = None


class ExecutionStepState(BaseModel):
    """Real execution state of one step in the multi-agent pipeline."""

    step_id: str
    agent_name: str
    label: str
    status: Literal["completed", "partial", "skipped", "failed"]
    duration_ms: float = 0.0
    detail: str = ""


class CoordinatorPlan(BaseModel):
    """Execution plan created by Agent 1 (Coordinator Agent)."""

    user_query: str
    retrieval_query: str = ""
    language: str = "en"
    mood: Optional[str] = None
    occasion: Optional[str] = None
    cuisine: Optional[str] = None
    location: Optional[str] = None
    max_cost: Optional[int] = None
    min_rating: Optional[float] = None
    preferred_experience: Optional[str] = None
    relevant_aspects: List[str] = Field(default_factory=list)
    requested_aspects: List[str] = Field(default_factory=list)
    scoring_weights: Dict[str, float] = Field(default_factory=dict)
    is_comparison_query: bool = False
    review_intent: Optional[str] = None  # "negative" | "positive" | None
    is_hotel_query: bool = False
    is_lodging_only: bool = False
    is_out_of_domain: bool = False
    is_greeting: bool = False
    greeting_reply: Optional[str] = None
    turn_type: Literal[
        "new_search",
        "followup",
        "filter_modification",
        "details",
        "comparison",
        "greeting",
        "casual",
        "unrelated",
    ] = "new_search"
    top_k_override: Optional[int] = None
    exclude_restaurant_ids: List[str] = Field(default_factory=list)
    clear_budget: bool = False


class ExtractedEvidenceItem(BaseModel):
    """Single deduplicated review or profile chunk extracted for a restaurant."""

    chunk_id: str
    chunk_type: str
    text: str
    sentiment_bucket: Optional[str] = None
    cosine_similarity: float
    source_review_ids: List[str] = Field(default_factory=list)


class ExtractedRestaurantEvidence(BaseModel):
    """Restaurant-specific evidence bundle produced by Agent 2 (Review Extraction Agent)."""

    restaurant_id: str
    restaurant_name: str
    location: Optional[str] = None
    address: Optional[str] = None
    listed_in_city: Optional[str] = None
    cuisine: Optional[str] = None
    cost: Optional[int] = None
    rating: Optional[float] = None
    review_count: Optional[int] = None
    best_similarity: float
    evidence_items: List[ExtractedEvidenceItem] = Field(default_factory=list)
    duplicate_chunks_removed: int = 0


class ReviewExtractionResult(BaseModel):
    """Output of Agent 2 (Review Extraction Agent)."""

    status: str
    restaurants: List[ExtractedRestaurantEvidence] = Field(default_factory=list)
    total_chunks_reviewed: int = 0
    duplicates_removed: int = 0


class AspectAnalysisResult(BaseModel):
    """Structured aspect evaluation returned by Food, Experience, and Value agents."""

    restaurant_id: str
    agent_name: str
    aspect_score: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    sub_scores: Dict[str, Optional[float]] = Field(default_factory=dict)
    positive_evidence: List[str] = Field(default_factory=list)
    negative_evidence: List[str] = Field(default_factory=list)
    overall_assessment: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    has_sufficient_evidence: bool = True
    source_chunk_ids: List[str] = Field(default_factory=list)


class VerifiedRestaurantEvidence(BaseModel):
    """Verification report produced by Agent 6 (Evidence Verification Agent)."""

    restaurant_id: str
    restaurant_name: str
    verified: bool
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_consistency: float = Field(default=0.0, ge=0.0, le=1.0)
    has_contradictions: bool = False
    contradiction_summary: Optional[str] = None
    rejected_claims: List[str] = Field(default_factory=list)
    missing_fields: List[str] = Field(default_factory=list)
    verified_positive_evidence: List[str] = Field(default_factory=list)
    verified_negative_evidence: List[str] = Field(default_factory=list)
    verified_chunk_ids: List[str] = Field(default_factory=list)
    occasion: Optional[str] = None
    occasion_evidence_level: str = "none"  # "explicit" | "indirect" | "none"
    occasion_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    occasion_evidence: List[str] = Field(default_factory=list)
    location_verified: bool = True
    verification_note: str = ""


class AgenticRestaurantResult(BaseModel):
    """Ranked restaurant output produced by Agent 7 (Decision and Ranking Agent)."""

    restaurant_id: str
    name: str
    rating: Optional[float] = None
    cost: Optional[int] = None
    cuisine: Optional[str] = None
    location: Optional[str] = None
    address: Optional[str] = None
    listed_in_city: Optional[str] = None
    food_score: Optional[float] = None
    ambience_score: Optional[float] = None
    service_score: Optional[float] = None
    value_score: Optional[float] = None
    overall_score: float
    confidence: float
    evidence: List[str] = Field(default_factory=list)
    positive_findings: List[str] = Field(default_factory=list)
    negative_findings: List[str] = Field(default_factory=list)
    neutral_findings: List[str] = Field(default_factory=list)
    mixed_findings: List[str] = Field(default_factory=list)
    sentiment_category: Optional[str] = None
    aspect_assessments: Dict[str, str] = Field(default_factory=dict)
    occasion: Optional[str] = None
    occasion_evidence_level: Optional[str] = None
    occasion_evidence: List[str] = Field(default_factory=list)
    explanation: str
    google_maps_url: Optional[str] = None


class AgenticRecommendResponse(BaseModel):
    """Top-level response for POST /api/agentic/recommend."""

    status: Literal["success", "no_matches", "out_of_domain", "greeting", "error"]
    agentic_mode: bool = True
    language: str = "en"
    message: Optional[str] = None
    restaurants: List[AgenticRestaurantResult] = Field(default_factory=list)
    agent_summary: Dict[str, Any] = Field(default_factory=dict)
    execution_metadata: Dict[str, Any] = Field(default_factory=dict)
    steps: List[ExecutionStepState] = Field(default_factory=list)
