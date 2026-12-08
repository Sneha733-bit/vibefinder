"""Phase 5 tests: semantic retrieval, ChromaDB filtering, deduplication, and edge cases.

Uses isolated temporary ChromaDB collections and mocked 384-dim embeddings so
the active Phase 4 indexing job is never touched or disturbed.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from app.services.embedding_service import EmbeddingError
from app.services.retrieval_service import (
    CollectionNotFoundError,
    FilterValidationError,
    RetrievalFilters,
    SemanticRetriever,
    cosine_distance_to_similarity,
)
from app.services.vector_store import get_chroma_collection


def _unit_vec(seed_idx: int) -> np.ndarray:
    """Create deterministic unit 384-dim vectors with controllable cosine similarity."""
    v = np.zeros((384,), dtype=np.float32)
    v[seed_idx] = 1.0
    return v


def _build_temp_collection(tmp_path: Path):
    col = get_chroma_collection(tmp_path / "chroma_test", "vibefinder_test", create_if_missing=True)
    # Orthogonal/controllable basis:
    # dim 0: peaceful/quiet dinner
    # dim 1: loud party
    # dim 2: unrelated
    v_quiet = _unit_vec(0)
    v_quiet_near = (0.9 * _unit_vec(0) + 0.4358899 * _unit_vec(1)).astype(np.float32)
    v_quiet_near /= np.linalg.norm(v_quiet_near)
    v_party = _unit_vec(1)
    v_other = _unit_vec(2)

    col.upsert(
        ids=["c_prof_1", "c_rev_1", "c_rev_2", "c_prof_2", "c_missing_rid"],
        embeddings=[
            v_quiet_near.tolist(),
            v_quiet.tolist(),
            v_party.tolist(),
            v_other.tolist(),
            v_quiet.tolist(),
        ],
        documents=[
            "Restaurant: Quiet Bistro\nLocation: Banashankari\nCuisines: North Indian, Cafe",
            "Customer Reviews:\n[Rated 4.5] Peaceful dinner spot with warm lighting.",
            "Customer Reviews:\n[Rated 2.0] Very loud music on weekends.",
            "Restaurant: Sparse Place\nNo customer reviews available.",
            "Orphan chunk without restaurant_id",
        ],
        metadatas=[
            {
                "restaurant_id": "rest_1",
                "restaurant_name": "Quiet Bistro",
                "chunk_type": "restaurant_profile",
                "location": "Banashankari",
                "cuisine": "North Indian, Cafe",
                "cost": 800,
                "rating": 4.3,
                "review_count": 2,
                "sentiment_bucket": "profile",
                "source_review_ids": "[]",
            },
            {
                "restaurant_id": "rest_1",
                "restaurant_name": "Quiet Bistro",
                "chunk_type": "review_evidence",
                "location": "Banashankari",
                "cuisine": "North Indian, Cafe",
                "cost": 800,
                "rating": 4.3,
                "review_count": 2,
                "sentiment_bucket": "positive",
                "source_review_ids": json.dumps(["rev_pos_1"]),
            },
            {
                "restaurant_id": "rest_1",
                "restaurant_name": "Quiet Bistro",
                "chunk_type": "review_evidence",
                "location": "Banashankari",
                "cuisine": "North Indian, Cafe",
                "cost": 800,
                "rating": 4.3,
                "review_count": 2,
                "sentiment_bucket": "negative",
                "source_review_ids": json.dumps(["rev_neg_1"]),
            },
            {
                "restaurant_id": "rest_2",
                "restaurant_name": "Sparse Place",
                "chunk_type": "restaurant_profile",
                "review_count": 0,
                "sentiment_bucket": "profile",
                "source_review_ids": "[]",
            },
            {
                "restaurant_name": "Orphan",
                "chunk_type": "review_evidence",
            },
        ],
    )
    return col


def test_cosine_distance_conversion() -> None:
    """Cosine distance converts cleanly to bounded cosine similarity."""
    assert cosine_distance_to_similarity(0.0) == 1.0
    assert cosine_distance_to_similarity(0.25) == 0.75
    assert cosine_distance_to_similarity(1.0) == 0.0


def test_empty_and_whitespace_query_handling(tmp_path: Path) -> None:
    """Empty or whitespace-only query without occasion returns empty_query without crashing."""
    col = _build_temp_collection(tmp_path)
    retriever = SemanticRetriever(collection=col, embed_fn=lambda _: _unit_vec(0)[None, :])

    res_empty = retriever.retrieve("")
    res_ws = retriever.retrieve("   \n\t  ")
    assert res_empty.status == "empty_query"
    assert res_empty.results == []
    assert res_ws.status == "empty_query"


def test_retrieval_deduplication_provenance_and_orphan_skip(tmp_path: Path) -> None:
    """Multiple chunks for one restaurant collapse into 1 result preserving profile + reviews."""
    col = _build_temp_collection(tmp_path)
    retriever = SemanticRetriever(collection=col, embed_fn=lambda _: _unit_vec(0)[None, :])

    res = retriever.retrieve("peaceful dinner", top_k=5, min_similarity=0.1)
    assert res.status == "ok"
    # rest_1 has 3 chunks -> deduplicated into 1 result; orphan without restaurant_id skipped
    ids = [r.restaurant_id for r in res.results]
    assert ids.count("rest_1") == 1
    assert "" not in ids

    rest_1 = next(r for r in res.results if r.restaurant_id == "rest_1")
    assert rest_1.has_sufficient_evidence is True
    assert len(rest_1.profile_chunks) == 1
    assert len(rest_1.review_chunks) == 2
    assert rest_1.best_similarity == 1.0
    pos_chunk = next(c for c in rest_1.review_chunks if c.sentiment_bucket == "positive")
    assert pos_chunk.source_review_ids == ["rev_pos_1"]
    assert pos_chunk.sentiment_source == "dataset_review_rating"

    rest_2 = next(r for r in res.results if r.restaurant_id == "rest_2")
    assert rest_2.has_sufficient_evidence is False
    assert rest_2.location is None
    assert rest_2.cost is None


def test_metadata_filters_and_invalid_filter_handling(tmp_path: Path) -> None:
    """Supported filters narrow results accurately; unsupported keys are ignored; invalid values error."""
    col = _build_temp_collection(tmp_path)
    retriever = SemanticRetriever(collection=col, embed_fn=lambda _: _unit_vec(0)[None, :])

    # Matching filters + unsupported filter key
    res_ok = retriever.retrieve(
        "peaceful dinner",
        filters={"location": "banashankari", "cuisine": "North Indian", "max_cost": 1000, "min_rating": 4.0, "parking": True},
        min_similarity=0.1,
    )
    assert res_ok.status == "ok"
    assert [r.restaurant_id for r in res_ok.results] == ["rest_1"]
    assert res_ok.ignored_filters == ["parking"]

    # Chunk type filter
    res_rev_only = retriever.retrieve(
        "peaceful dinner",
        filters=RetrievalFilters(chunk_type="review_evidence"),
        min_similarity=0.1,
    )
    assert res_rev_only.status == "ok"
    assert len(res_rev_only.results[0].profile_chunks) == 0
    assert len(res_rev_only.results[0].review_chunks) == 2

    # Filters eliminating all results
    res_none = retriever.retrieve(
        "peaceful dinner",
        filters=RetrievalFilters(max_cost=200),
        min_similarity=0.1,
    )
    assert res_none.status == "no_matches"
    assert res_none.results == []

    # Invalid filter values
    with pytest.raises(FilterValidationError):
        retriever.retrieve("dinner", filters={"max_cost": -50})
    with pytest.raises(FilterValidationError):
        retriever.retrieve("dinner", filters={"min_rating": 6.0})
    with pytest.raises(FilterValidationError):
        retriever.retrieve("dinner", filters={"chunk_type": "invalid_type"})


def test_low_similarity_collection_not_found_and_dim_mismatch(tmp_path: Path) -> None:
    """Handles low similarity, missing ChromaDB collection, and embedding dimension mismatch."""
    col = _build_temp_collection(tmp_path)

    # Query vector orthogonal to all stored vectors -> similarity ~ 0.0 < min_similarity=0.5
    retriever_low = SemanticRetriever(collection=col, embed_fn=lambda _: _unit_vec(10)[None, :])
    res_low = retriever_low.retrieve("underwater space cafe", min_similarity=0.5)
    assert res_low.status == "low_similarity"

    # Dimension mismatch
    retriever_bad_dim = SemanticRetriever(collection=col, embed_fn=lambda _: np.ones((1, 128), dtype=np.float32))
    with pytest.raises(EmbeddingError):
        retriever_bad_dim.retrieve("dinner")

    # Collection not found
    retriever_missing = SemanticRetriever(chroma_dir=tmp_path / "does_not_exist", collection_name="missing_col")
    with pytest.raises(CollectionNotFoundError):
        retriever_missing.retrieve("dinner")
