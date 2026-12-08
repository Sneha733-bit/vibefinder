"""Phase 4 tests: FastEmbed validation, ChromaDB persistent collection, metadata, and checkpoints."""

import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from app.services.embedding_service import EmbeddingError, l2_normalize_and_validate
from app.services.vector_store import (
    CorruptedVectorStoreError,
    IncompatibleCheckpointError,
    VectorStoreError,
    build_sqlite_metadata,
    build_vector_store,
    get_chroma_collection,
    sanitize_chroma_metadata,
)


def _mock_embed(texts) -> np.ndarray:
    """Deterministic 384-dim non-unit vectors for unit testing without downloading models."""
    vecs = []
    for idx, t in enumerate(texts):
        rng = np.random.default_rng(abs(hash(t)) % (2**31) + idx + 1)
        vecs.append(rng.normal(size=(384,)).astype(np.float32) * 5.0)
    return np.vstack(vecs)


def _write_sample_chunks(path: Path, count: int = 5) -> list[dict]:
    chunks = []
    for i in range(count):
        is_profile = i % 2 == 0
        chunks.append(
            {
                "chunk_id": f"chunk_{i}",
                "restaurant_id": f"rest_{i % 2}",
                "chunk_type": "restaurant_profile" if is_profile else "review_evidence",
                "restaurant_name": f"Place {i % 2}",
                "source_review_ids": [] if is_profile else [f"rev_{i}"],
                "location": "Banashankari" if i % 2 == 0 else None,
                "cuisine": "North Indian" if i % 2 == 0 else None,
                "cost": 800 if i % 2 == 0 else None,
                "rating": 4.1 if i % 2 == 0 else None,
                "sentiment_labels": [] if is_profile else ["positive"],
                "chunk_text": f"Sample searchable chunk text number {i}",
            }
        )
    path.write_text("\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8")
    return chunks


def test_embedding_dimension_and_normalization() -> None:
    """l2_normalize_and_validate enforces 384 dims, finiteness, and unit L2 norms."""
    raw = _mock_embed(["quiet dinner", "birthday celebration"])
    normed = l2_normalize_and_validate(raw, expected_dim=384)
    assert normed.dtype == np.float32
    assert normed.shape == (2, 384)
    assert np.allclose(np.linalg.norm(normed, axis=1), 1.0, atol=1e-5)

    with pytest.raises(EmbeddingError):
        l2_normalize_and_validate(np.ones((2, 128), dtype=np.float32), expected_dim=384)


def test_sanitize_chroma_metadata_omits_none_and_serializes_lists() -> None:
    """ChromaDB metadata omits None values and serializes list fields to scalar JSON strings."""
    chunk = {
        "chunk_id": "c1",
        "restaurant_id": "r1",
        "restaurant_name": "Cafe Vibe",
        "chunk_type": "review_evidence",
        "location": None,
        "cuisine": "Cafe",
        "cost": None,
        "rating": 4.2,
        "sentiment_labels": ["positive", "negative"],
        "source_review_ids": ["rev_1", "rev_2"],
        "chunk_text": "Nice coffee.",
    }
    meta = sanitize_chroma_metadata(chunk, review_count=12)
    assert "location" not in meta
    assert "cost" not in meta
    assert meta["cuisine"] == "Cafe"
    assert meta["rating"] == 4.2
    assert meta["review_count"] == 12
    assert meta["sentiment_bucket"] == "positive,negative"
    assert json.loads(meta["source_review_ids"]) == ["rev_1", "rev_2"]


def test_chromadb_indexing_persistence_cosine_and_sqlite_parity(tmp_path: Path) -> None:
    """build_vector_store persists ChromaDB collection with cosine space and SQLite metadata."""
    chunks_path = tmp_path / "chunks.jsonl"
    rest_path = tmp_path / "restaurants.jsonl"
    vs_dir = tmp_path / "vector_store"
    db_path = tmp_path / "vibefinder.db"

    _write_sample_chunks(chunks_path, count=5)
    rest_path.write_text(
        json.dumps({"restaurant_id": "rest_0", "name": "Place 0", "location": "Banashankari", "review_count": 3}) + "\n"
        + json.dumps({"restaurant_id": "rest_1", "name": "Place 1", "location": None, "review_count": 1}) + "\n",
        encoding="utf-8",
    )

    meta = build_vector_store(
        chunks_path=chunks_path,
        vector_store_dir=vs_dir,
        embed_fn=_mock_embed,
        restaurants_path=rest_path,
        batch_size=2,
        checkpoint_every=2,
        source_revision="rev_test_1",
    )

    assert meta["vector_db"] == "ChromaDB"
    assert meta["collection_name"] == "vibefinder_restaurants"
    assert meta["similarity_metric"] == "cosine"
    assert meta["embedding_dimension"] == 384
    assert meta["total_vectors"] == 5
    assert (vs_dir / "index_metadata.json").exists()
    assert (vs_dir / "indexing_report.md").exists()

    col = get_chroma_collection(vs_dir / "chroma_db", "vibefinder_restaurants", create_if_missing=False)
    assert col.count() == 5
    assert col.metadata["hnsw:space"] == "cosine"

    fetched = col.get(ids=["chunk_0"], include=["documents", "metadatas"])
    assert fetched["documents"][0] == "Sample searchable chunk text number 0"
    assert fetched["metadatas"][0]["restaurant_id"] == "rest_0"
    assert fetched["metadatas"][0]["review_count"] == 3
    assert fetched["metadatas"][0]["sentiment_bucket"] == "profile"

    sqlite_counts = build_sqlite_metadata(rest_path, chunks_path, db_path)
    assert sqlite_counts == {"restaurants": 2, "chunks": 5}
    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT restaurant_id FROM chunks WHERE chunk_id = 'chunk_3'").fetchone()
    conn.close()
    assert row == ("rest_1",)


def test_checkpoint_resume_and_no_duplicates(tmp_path: Path) -> None:
    """Interrupted ChromaDB build resumes cleanly without duplicating already-indexed chunks."""
    chunks_path = tmp_path / "chunks.jsonl"
    vs_dir = tmp_path / "vector_store"
    _write_sample_chunks(chunks_path, count=5)

    embedded_batches: list[list[str]] = []

    def tracking_embed(texts):
        embedded_batches.append(list(texts))
        return _mock_embed(texts)

    partial = build_vector_store(
        chunks_path=chunks_path,
        vector_store_dir=vs_dir,
        embed_fn=tracking_embed,
        batch_size=2,
        checkpoint_every=2,
        stop_after_batches=1,
        source_revision="rev_1",
    )
    assert partial["status"] == "interrupted_checkpoint_saved"
    assert partial["processed_count"] == 2

    embedded_batches.clear()
    final_meta = build_vector_store(
        chunks_path=chunks_path,
        vector_store_dir=vs_dir,
        embed_fn=tracking_embed,
        batch_size=2,
        checkpoint_every=2,
        source_revision="rev_1",
    )
    assert final_meta["total_vectors"] == 5
    assert sum(len(b) for b in embedded_batches) == 3

    col = get_chroma_collection(vs_dir / "chroma_db", "vibefinder_restaurants", create_if_missing=False)
    assert col.count() == 5


def test_incompatible_checkpoint_and_missing_collection_errors(tmp_path: Path) -> None:
    """Incompatible checkpoint and missing collection raise explicit errors."""
    chunks_path = tmp_path / "chunks.jsonl"
    vs_dir = tmp_path / "vector_store"
    _write_sample_chunks(chunks_path, count=4)

    build_vector_store(
        chunks_path=chunks_path,
        vector_store_dir=vs_dir,
        embed_fn=_mock_embed,
        embedding_model="BAAI/bge-small-en-v1.5",
        batch_size=2,
        checkpoint_every=2,
        stop_after_batches=1,
    )

    with pytest.raises(IncompatibleCheckpointError):
        build_vector_store(
            chunks_path=chunks_path,
            vector_store_dir=vs_dir,
            embed_fn=_mock_embed,
            embedding_model="other/model",
            batch_size=2,
        )

    empty_chunks = tmp_path / "empty.jsonl"
    empty_chunks.write_text("", encoding="utf-8")
    with pytest.raises(VectorStoreError):
        build_vector_store(empty_chunks, tmp_path / "empty_vs", embed_fn=_mock_embed)

    with pytest.raises(CorruptedVectorStoreError):
        get_chroma_collection(tmp_path / "nonexistent_chroma", "vibefinder_restaurants", create_if_missing=False)
