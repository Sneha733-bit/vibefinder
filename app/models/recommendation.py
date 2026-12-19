"""Structured Pydantic models for Phase 6 & Phase 7 recommendations and guardrails."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

VALID_OCCASIONS: tuple[str, ...] = (
    "Birthday",
    "Anniversary",
    "Vacation / Trip",
    "Family outing",
    "Friends' meetup",
    "Date night",
    "Casual dining",
    "Business meeting",
    "Other / Custom",
)


class EmotionOccasionSignal(BaseModel):
    """Feature A: AI-inferred experience and occasion alignment from review text."""

    occasion: Optional[str] = None
    extracted_themes: List[str] = Field(default_factory=list)
    suitability_status: Literal["aligned", "caution", "unknown"]
    evidence_level: Optional[str] = None  # "explicit" | "indirect" | "none"
    explanation: str
    signal_source: str = "ai_inferred_from_review_text"


class VibeTruthReport(BaseModel):
    """Feature B: Conflict and complaint detector across positive and negative reviews."""

    has_conflict: bool
    status: Literal[
        "aligned",
        "conflict_detected",
        "positive_only",
        "negative_only",
        "insufficient_evidence",
    ]
    positive_signals: List[str] = Field(default_factory=list)
    negative_signals: List[str] = Field(default_factory=list)
    repeated_complaints: List[str] = Field(default_factory=list)
    conflict_summary: str
    source_chunk_ids: List[str] = Field(default_factory=list)


class VibeDNACard(BaseModel):
    """Feature C: Structured experience profile grounded in dataset facts and reviews."""

    restaurant_name: str
    cuisine: Optional[str] = None
    location: Optional[str] = None
    address: Optional[str] = None
    listed_in_city: Optional[str] = None
    cost: Optional[int] = None
    dataset_rating: Optional[float] = None
    review_count: Optional[int] = None
    main_experience_themes: List[str] = Field(default_factory=list)
    positive_evidence_summary: str
    negative_evidence_summary: Optional[str] = None
    occasion_compatibility: str
    evidence_confidence: Literal["high", "medium", "low", "insufficient"]
    source_chunk_ids: List[str] = Field(default_factory=list)


class HiddenGemCandidate(BaseModel):
    """Feature D: Lesser-reviewed restaurant with strong supporting review evidence."""

    restaurant_id: str
    restaurant_name: str
    location: Optional[str] = None
    address: Optional[str] = None
    listed_in_city: Optional[str] = None
    cuisine: Optional[str] = None
    cost: Optional[int] = None
    rating: Optional[float] = None
    review_count: int
    best_similarity: float
    qualification_reason: str
    limited_evidence_note: str
    source_chunk_ids: List[str] = Field(default_factory=list)


class VibeRescueAlternative(BaseModel):
    """Closest evidence-supported alternative returned when strong matches are unavailable."""

    restaurant_id: str
    restaurant_name: str
    location: Optional[str] = None
    address: Optional[str] = None
    listed_in_city: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    image_url: Optional[str] = None
    cuisine: Optional[str] = None
    cost: Optional[int] = None
    rating: Optional[float] = None
    best_similarity: float
    mismatch_explanation: str
    positive_evidence: Optional[str] = None
    negative_evidence: Optional[str] = None
    source_chunk_ids: List[str] = Field(default_factory=list)


class VibeRescueResponse(BaseModel):
    """Feature E: Fallback alternatives and guidance when strong matches do not exist."""

    triggered: bool
    reason: str
    suggested_relaxation: Optional[str] = None
    alternatives: List[VibeRescueAlternative] = Field(default_factory=list, max_length=3)


class RestaurantRecommendation(BaseModel):
    """Single grounded restaurant recommendation backed by retrieved evidence."""

    restaurant_id: str
    restaurant_name: str
    rating: Optional[float] = None
    cost: Optional[int] = None
    cuisine: Optional[str] = None
    location: Optional[str] = None
    address: Optional[str] = None
    listed_in_city: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    image_url: Optional[str] = None
    match_reason: str
    positive_evidence: str
    negative_evidence: Optional[str] = None
    neutral_evidence: Optional[str] = None
    mixed_evidence: Optional[str] = None
    sentiment_category: Optional[str] = None  # "Positive" | "Negative" | "Neutral" | "Mixed"
    occasion_suitability: str
    evidence_confidence: Literal["high", "medium", "low", "insufficient"]
    source_chunk_ids: List[str] = Field(default_factory=list)
    # Phase 7 optional feature cards
    emotion_occasion: Optional[EmotionOccasionSignal] = None
    vibe_truth: Optional[VibeTruthReport] = None
    vibe_dna: Optional[VibeDNACard] = None


class RecommendationResponse(BaseModel):
    """Top-level response for Phase 6 & Phase 7 recommendations."""

    status: Literal["ok", "insufficient_evidence", "fallback", "error"]
    user_query: str
    occasion: Optional[str] = None
    recommendations: List[RestaurantRecommendation] = Field(default_factory=list, max_length=3)
    insufficient_evidence_reason: Optional[str] = None
    model_used: Optional[str] = None
    error_message: Optional[str] = None
    # Phase 7 optional feature payloads
    hidden_gem: Optional[HiddenGemCandidate] = None
    vibe_rescue: Optional[VibeRescueResponse] = None
    guardrail_warnings: List[str] = Field(default_factory=list)
