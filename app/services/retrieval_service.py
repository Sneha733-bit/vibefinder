"""Semantic retrieval service using FastEmbed and persistent ChromaDB (Phase 5).

Connects to the completed `vibefinder_restaurants` ChromaDB collection configured
with cosine similarity, applies validated metadata filters, deduplicates results
by `restaurant_id`, and preserves original review text and provenance IDs.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from app.services.cache import BoundedTTLCache, build_cache_key
from app.services.location_intelligence import matches_requested_location
from app.services.embedding_service import (
    DEFAULT_EMBEDDING_MODEL,
    EXPECTED_EMBEDDING_DIM,
    EmbeddingService,
    l2_normalize_and_validate,
)
from app.services.vector_store import (
    DEFAULT_COLLECTION_NAME,
    CorruptedVectorStoreError,
    get_chroma_collection,
)

logger = logging.getLogger(__name__)

VALID_CHUNK_TYPES = {"restaurant_profile", "review_evidence"}

OCCASION_SEMANTIC_CUES: Dict[str, str] = {
    "birthday": "birthday celebration group friendly festive ambience desserts",
    "anniversary": "anniversary romantic intimate quiet lighting special dinner",
    "vacation / trip": "memorable local dining experience popular atmosphere",
    "family outing": "family friendly spacious seating comfortable all ages",
    "friends' meetup": "casual hangout lively group seating conversation",
    "date night": "romantic cozy seating warm lighting quiet conversation",
    "casual dining": "relaxed everyday dining comfortable good food",
    "business meeting": "quiet professional seating attentive service conversation",
}


class RetrievalError(Exception):
    """Base exception for Phase 5 semantic retrieval."""


class FilterValidationError(RetrievalError):
    """Raised when user-supplied metadata filters are invalid."""


class CollectionNotFoundError(RetrievalError):
    """Raised when the target ChromaDB collection does not exist."""


class RetrievalFilters(BaseModel):
    """Validated metadata filters backed by verified ChromaDB/dataset fields."""

    location: Optional[str] = None
    cuisine: Optional[str] = None
    max_cost: Optional[int] = Field(default=None, gt=0)
    min_rating: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    chunk_type: Optional[str] = None


class RetrievedChunk(BaseModel):
    """Single retrieved ChromaDB chunk with cosine similarity and provenance."""

    chunk_id: str
    chunk_type: str
    document: str
    cosine_distance: float
    cosine_similarity: float
    sentiment_bucket: Optional[str] = None
    sentiment_source: Optional[str] = None
    source_review_ids: List[str] = Field(default_factory=list)


class RestaurantRetrievalResult(BaseModel):
    """Deduplicated restaurant candidate with profile and customer-review evidence."""

    restaurant_id: str
    restaurant_name: str
    location: Optional[str] = None
    address: Optional[str] = None
    listed_in_city: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    cuisine: Optional[str] = None
    cost: Optional[int] = None
    rating: Optional[float] = None
    review_count: Optional[int] = None
    best_similarity: float
    matched_chunk_count: int
    has_sufficient_evidence: bool
    profile_chunks: List[RetrievedChunk] = Field(default_factory=list)
    review_chunks: List[RetrievedChunk] = Field(default_factory=list)


class RetrievalResponse(BaseModel):
    """Structured output of semantic retrieval."""

    status: str  # "ok" | "empty_query" | "no_matches" | "low_similarity"
    query_used: str
    occasion: Optional[str] = None
    total_candidates: int = 0
    ignored_filters: List[str] = Field(default_factory=list)
    message: Optional[str] = None
    results: List[RestaurantRetrievalResult] = Field(default_factory=list)


def cosine_distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance (1 - cos_sim) to bounded cosine similarity [-1, 1]."""
    sim = 1.0 - float(distance)
    return round(max(-1.0, min(1.0, sim)), 4)


def build_chroma_where_filter(filters: Optional[RetrievalFilters]) -> Optional[Dict[str, Any]]:
    """Build ChromaDB-compatible scalar `where` clause for numeric/exact metadata."""
    if filters is None:
        return None

    clauses: List[Dict[str, Any]] = []
    if filters.max_cost is not None:
        clauses.append({"cost": {"$lte": int(filters.max_cost)}})
    if filters.min_rating is not None:
        clauses.append({"rating": {"$gte": float(filters.min_rating)}})
    if filters.chunk_type is not None:
        clauses.append({"chunk_type": {"$eq": filters.chunk_type}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _parse_source_review_ids(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return []
    return []


def _matches_text_filters(meta: Dict[str, Any], filters: Optional[RetrievalFilters]) -> bool:
    """Apply case-insensitive substring matching for location and cuisine without fabricating."""
    if filters is None:
        return True

    if filters.location:
        if not matches_requested_location(
            filters.location,
            location=meta.get("location"),
            address=meta.get("address"),
            listed_in_city=meta.get("listed_in_city"),
        ):
            return False

    if filters.cuisine:
        cui_val = meta.get("cuisine")
        if not cui_val or filters.cuisine.strip().lower() not in str(cui_val).lower():
            return False

    return True


class SemanticRetriever:
    """Retrieves and deduplicates restaurant evidence from persistent ChromaDB."""

    def __init__(
        self,
        chroma_dir: Optional[Path] = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        collection: Any = None,
        embedding_service: Optional[EmbeddingService] = None,
        embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
        expected_dim: int = EXPECTED_EMBEDDING_DIM,
    ) -> None:
        self.chroma_dir = Path(chroma_dir) if chroma_dir else Path("data/vector_store/chroma_db")
        self.collection_name = collection_name
        self._collection = collection
        self._embedding_service = embedding_service
        self._embed_fn = embed_fn
        self.expected_dim = expected_dim
        self._retrieval_cache = BoundedTTLCache(max_entries=128, ttl_seconds=300.0)

    def _get_collection(self):
        if self._collection is None:
            try:
                self._collection = get_chroma_collection(
                    chroma_dir=self.chroma_dir,
                    collection_name=self.collection_name,
                    create_if_missing=False,
                )
            except CorruptedVectorStoreError as exc:
                raise CollectionNotFoundError(str(exc)) from exc
        return self._collection

    def _embed_query(self, text: str) -> np.ndarray:
        if self._embed_fn is not None:
            raw = self._embed_fn([text])
        else:
            if self._embedding_service is None:
                threads_val = os.environ.get("FASTEMBED_THREADS", "1")
                self._embedding_service = EmbeddingService(
                    model_name=DEFAULT_EMBEDDING_MODEL,
                    expected_dim=self.expected_dim,
                    cache_dir="data/raw/fastembed_cache",
                    threads=int(threads_val) if threads_val else 1,
                )
            raw = self._embedding_service.embed_texts([text], batch_size=1)
        return l2_normalize_and_validate(raw, expected_dim=self.expected_dim)

    def retrieve(
        self,
        query: str,
        occasion: Optional[str] = None,
        filters: Optional[RetrievalFilters | Dict[str, Any]] = None,
        top_k: int = 5,
        overfetch_k: int = 60,
        min_similarity: float = 0.25,
    ) -> RetrievalResponse:
        """Embed query, search ChromaDB with cosine similarity, filter, and deduplicate."""
        clean_query = (query or "").strip()
        clean_occasion = (occasion or "").strip() or None

        if top_k <= 0:
            raise FilterValidationError("top_k must be a positive integer.")

        ignored_filters: List[str] = []
        validated_filters: Optional[RetrievalFilters] = None
        if isinstance(filters, RetrievalFilters):
            validated_filters = filters
        elif isinstance(filters, dict):
            known_keys = set(RetrievalFilters.model_fields.keys())
            ignored_filters = sorted(k for k in filters.keys() if k not in known_keys)
            clean_dict = {k: v for k, v in filters.items() if k in known_keys}
            try:
                validated_filters = RetrievalFilters(**clean_dict)
            except ValidationError as exc:
                raise FilterValidationError(f"Invalid filter parameters: {exc}") from exc

        if validated_filters and validated_filters.chunk_type:
            if validated_filters.chunk_type not in VALID_CHUNK_TYPES:
                raise FilterValidationError(
                    f"Unsupported chunk_type '{validated_filters.chunk_type}'. "
                    f"Must be one of {sorted(VALID_CHUNK_TYPES)}."
                )

        if not clean_query and not clean_occasion:
            return RetrievalResponse(
                status="empty_query",
                query_used="",
                occasion=None,
                ignored_filters=ignored_filters,
                message="Please describe the dining vibe you want or select an occasion.",
                results=[],
            )

        cache_key = build_cache_key(
            "retrieval",
            clean_query.lower(),
            clean_occasion.lower() if clean_occasion else None,
            validated_filters.model_dump() if validated_filters else None,
            top_k,
            overfetch_k,
            min_similarity,
        )
        cached_resp = self._retrieval_cache.get(cache_key)
        if cached_resp is not None:
            return cached_resp

        # Build query string; occasion expands semantic intent without acting as verified fact
        query_parts = [clean_query] if clean_query else []
        if clean_occasion:
            cues = OCCASION_SEMANTIC_CUES.get(clean_occasion.lower(), clean_occasion)
            query_parts.append(f"Occasion preference: {clean_occasion}. {cues}")
        query_used = " ".join(query_parts).strip()

        collection = self._get_collection()
        total_in_col = collection.count()
        if total_in_col == 0:
            return RetrievalResponse(
                status="no_matches",
                query_used=query_used,
                occasion=clean_occasion,
                ignored_filters=ignored_filters,
                message="No restaurant chunks are currently indexed in ChromaDB.",
                results=[],
            )

        query_vec = self._embed_query(query_used)
        where_clause = build_chroma_where_filter(validated_filters)
        has_text_filter = bool(validated_filters and (validated_filters.location or validated_filters.cuisine))
        effective_overfetch = overfetch_k if has_text_filter else min(overfetch_k, max(top_k * 5, 25))
        n_results = min(max(effective_overfetch, top_k * 5), total_in_col)

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": query_vec.tolist(),
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_clause is not None:
            query_kwargs["where"] = where_clause

        raw = collection.query(**query_kwargs)

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        if not ids:
            return RetrievalResponse(
                status="no_matches",
                query_used=query_used,
                occasion=clean_occasion,
                ignored_filters=ignored_filters,
                message="No restaurants matched your filters.",
                results=[],
            )

        grouped: Dict[str, Dict[str, Any]] = {}
        seen_chunk_ids: set[str] = set()

        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            if not cid or cid in seen_chunk_ids:
                continue
            meta = meta or {}
            rid = meta.get("restaurant_id")
            if not rid or not str(rid).strip():
                continue
            if not _matches_text_filters(meta, validated_filters):
                continue

            seen_chunk_ids.add(str(cid))
            rid_str = str(rid)
            sim = cosine_distance_to_similarity(dist)
            ctype = str(meta.get("chunk_type") or "unknown")
            sentiment = meta.get("sentiment_bucket")

            chunk_obj = RetrievedChunk(
                chunk_id=str(cid),
                chunk_type=ctype,
                document=str(doc or ""),
                cosine_distance=round(float(dist), 4),
                cosine_similarity=sim,
                sentiment_bucket=str(sentiment) if sentiment is not None else None,
                sentiment_source="dataset_review_rating" if ctype == "review_evidence" and sentiment else None,
                source_review_ids=_parse_source_review_ids(meta.get("source_review_ids")),
            )

            if rid_str not in grouped:
                grouped[rid_str] = {
                    "restaurant_id": rid_str,
                    "restaurant_name": str(meta.get("restaurant_name") or "Unknown"),
                    "location": meta.get("location"),
                    "cuisine": meta.get("cuisine"),
                    "cost": meta.get("cost"),
                    "rating": meta.get("rating"),
                    "review_count": meta.get("review_count"),
                    "best_similarity": sim,
                    "profile_chunks": [],
                    "review_chunks": [],
                }
            else:
                entry = grouped[rid_str]
                if sim > entry["best_similarity"]:
                    entry["best_similarity"] = sim
                for field in ("location", "cuisine", "cost", "rating", "review_count"):
                    if entry[field] is None and meta.get(field) is not None:
                        entry[field] = meta[field]

            if ctype == "restaurant_profile":
                grouped[rid_str]["profile_chunks"].append(chunk_obj)
            else:
                grouped[rid_str]["review_chunks"].append(chunk_obj)

        if not grouped:
            return RetrievalResponse(
                status="no_matches",
                query_used=query_used,
                occasion=clean_occasion,
                ignored_filters=ignored_filters,
                message="No restaurants matched your location or cuisine filters.",
                results=[],
            )

        candidates: List[RestaurantRetrievalResult] = []
        for entry in grouped.values():
            matched_count = len(entry["profile_chunks"]) + len(entry["review_chunks"])
            has_evidence = len(entry["review_chunks"]) > 0 or (entry.get("review_count") or 0) > 0
            candidates.append(
                RestaurantRetrievalResult(
                    restaurant_id=entry["restaurant_id"],
                    restaurant_name=entry["restaurant_name"],
                    location=entry["location"],
                    cuisine=entry["cuisine"],
                    cost=entry["cost"],
                    rating=entry["rating"],
                    review_count=entry["review_count"],
                    best_similarity=entry["best_similarity"],
                    matched_chunk_count=matched_count,
                    has_sufficient_evidence=has_evidence,
                    profile_chunks=entry["profile_chunks"],
                    review_chunks=entry["review_chunks"],
                )
            )

        candidates.sort(
            key=lambda r: (r.best_similarity, r.matched_chunk_count, r.rating or 0.0),
            reverse=True,
        )
        top_results = candidates[:top_k]

        if top_results[0].best_similarity < min_similarity:
            resp = RetrievalResponse(
                status="low_similarity",
                query_used=query_used,
                occasion=clean_occasion,
                total_candidates=len(candidates),
                ignored_filters=ignored_filters,
                message="Retrieved matches have low semantic similarity to your request.",
                results=top_results,
            )
            self._retrieval_cache.set(cache_key, resp)
            return resp

        resp = RetrievalResponse(
            status="ok",
            query_used=query_used,
            occasion=clean_occasion,
            total_candidates=len(candidates),
            ignored_filters=ignored_filters,
            results=top_results,
        )
        self._retrieval_cache.set(cache_key, resp)
        return resp
