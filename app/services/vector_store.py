"""ChromaDB persistent vector store, checkpointing, and SQLite metadata builder (Phase 4)."""

import gc
import json
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings
import numpy as np

from app.services.embedding_service import (
    DEFAULT_EMBEDDING_MODEL,
    EXPECTED_EMBEDDING_DIM,
    l2_normalize_and_validate,
)

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION_NAME = "vibefinder_restaurants"


class VectorStoreError(Exception):
    """Base exception for ChromaDB vector store operations."""


class IncompatibleCheckpointError(VectorStoreError):
    """Raised when an existing checkpoint does not match current model, collection, or dataset."""


class CorruptedVectorStoreError(VectorStoreError):
    """Raised when the ChromaDB collection or checkpoint state is missing or corrupted."""


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sanitize_chroma_metadata(
    chunk: Dict[str, Any],
    review_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Convert chunk metadata into ChromaDB-supported scalar types without inventing missing values."""
    meta: Dict[str, Any] = {
        "restaurant_id": str(chunk["restaurant_id"]),
        "restaurant_name": str(chunk["restaurant_name"]),
        "chunk_type": str(chunk["chunk_type"]),
        "source_review_ids": json.dumps(chunk.get("source_review_ids") or []),
    }

    if chunk.get("location") is not None and str(chunk["location"]).strip():
        meta["location"] = str(chunk["location"])
    if chunk.get("cuisine") is not None and str(chunk["cuisine"]).strip():
        meta["cuisine"] = str(chunk["cuisine"])
    if chunk.get("cost") is not None:
        meta["cost"] = int(chunk["cost"])
    if chunk.get("rating") is not None:
        meta["rating"] = float(chunk["rating"])

    resolved_rc = review_count if review_count is not None else chunk.get("review_count")
    if resolved_rc is not None:
        meta["review_count"] = int(resolved_rc)

    if chunk["chunk_type"] == "restaurant_profile":
        meta["sentiment_bucket"] = "profile"
    else:
        labels = chunk.get("sentiment_labels") or []
        meta["sentiment_bucket"] = ",".join(str(x) for x in labels) if labels else "unknown"

    return meta


def get_chroma_client(chroma_dir: Path) -> chromadb.PersistentClient:
    """Create a persistent ChromaDB client with anonymized telemetry disabled."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_chroma_collection(
    chroma_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    create_if_missing: bool = True,
):
    """Open (or create) the ChromaDB collection configured for cosine similarity."""
    client = get_chroma_client(chroma_dir)
    if create_if_missing:
        return client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
    try:
        return client.get_collection(name=collection_name)
    except Exception as exc:
        raise CorruptedVectorStoreError(
            f"ChromaDB collection '{collection_name}' not found in '{chroma_dir}': {exc}"
        ) from exc


def load_review_counts(restaurants_path: Optional[Path]) -> Dict[str, int]:
    """Load {restaurant_id: review_count} from cleaned restaurants JSONL if available."""
    counts: Dict[str, int] = {}
    if restaurants_path and restaurants_path.exists():
        with restaurants_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "restaurant_id" in row and row.get("review_count") is not None:
                    counts[str(row["restaurant_id"])] = int(row["review_count"])
    return counts


def build_sqlite_metadata(
    restaurants_path: Path,
    chunks_path: Path,
    db_path: Path,
) -> Dict[str, int]:
    """Build disk-backed SQLite metadata DB for fast relational filtering and full restaurant lookup."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_path.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(str(tmp_db))
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.executescript(
            """
            CREATE TABLE restaurants (
                restaurant_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                canonical_url TEXT,
                address TEXT,
                location TEXT,
                listed_in_city TEXT,
                listed_in_type TEXT,
                rest_type TEXT,
                cuisines TEXT,
                dish_liked TEXT,
                approx_cost_raw TEXT,
                approx_cost_num INTEGER,
                rate_raw TEXT,
                rate_num REAL,
                votes INTEGER,
                online_order TEXT,
                book_table TEXT,
                review_count INTEGER DEFAULT 0
            );

            CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                restaurant_id TEXT NOT NULL REFERENCES restaurants(restaurant_id),
                chunk_type TEXT NOT NULL,
                sentiment_labels TEXT,
                source_review_ids TEXT,
                chunk_text TEXT NOT NULL
            );

            CREATE INDEX idx_restaurants_location ON restaurants(location);
            CREATE INDEX idx_restaurants_cost ON restaurants(approx_cost_num);
            CREATE INDEX idx_restaurants_rate ON restaurants(rate_num);
            CREATE INDEX idx_chunks_restaurant ON chunks(restaurant_id);
            """
        )

        rest_count = 0
        if restaurants_path.exists():
            with restaurants_path.open("r", encoding="utf-8") as fh:
                batch: List[tuple] = []
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    batch.append(
                        (
                            r["restaurant_id"],
                            r["name"],
                            r.get("canonical_url"),
                            r.get("address"),
                            r.get("location"),
                            r.get("listed_in_city"),
                            r.get("listed_in_type"),
                            r.get("rest_type"),
                            r.get("cuisines"),
                            r.get("dish_liked"),
                            r.get("approx_cost_raw"),
                            r.get("approx_cost_num"),
                            r.get("rate_raw"),
                            r.get("rate_num"),
                            r.get("votes"),
                            r.get("online_order"),
                            r.get("book_table"),
                            r.get("review_count", 0),
                        )
                    )
                    rest_count += 1
                    if len(batch) >= 1000:
                        conn.executemany(
                            "INSERT INTO restaurants VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            batch,
                        )
                        batch.clear()
                if batch:
                    conn.executemany(
                        "INSERT INTO restaurants VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch,
                    )

        chunk_count = 0
        with chunks_path.open("r", encoding="utf-8") as fh:
            batch = []
            for line in fh:
                if not line.strip():
                    continue
                c = json.loads(line)
                batch.append(
                    (
                        c["chunk_id"],
                        c["restaurant_id"],
                        c["chunk_type"],
                        json.dumps(c.get("sentiment_labels") or []),
                        json.dumps(c.get("source_review_ids") or []),
                        c["chunk_text"],
                    )
                )
                chunk_count += 1
                if len(batch) >= 1000:
                    conn.executemany(
                        "INSERT INTO chunks VALUES (?,?,?,?,?,?)",
                        batch,
                    )
                    batch.clear()
            if batch:
                conn.executemany(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?)",
                    batch,
                )

        conn.commit()
    finally:
        conn.close()

    tmp_db.replace(db_path)
    return {"restaurants": rest_count, "chunks": chunk_count}


def build_vector_store(
    chunks_path: Path,
    vector_store_dir: Path,
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    restaurants_path: Optional[Path] = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_dim: int = EXPECTED_EMBEDDING_DIM,
    dataset_id: str = "ManikaSaini/zomato-restaurant-recommendation",
    dataset_split: str = "train",
    source_revision: Optional[str] = None,
    batch_size: int = 64,
    checkpoint_every: int = 2000,
    clean_rebuild: bool = False,
    stop_after_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Index chunks into persistent ChromaDB with checkpointing, resume, and idempotent upserts."""
    if not chunks_path.exists():
        raise VectorStoreError(f"Chunks file not found: {chunks_path}")

    vector_store_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir = vector_store_dir / "chroma_db"
    ckpt_state_path = vector_store_dir / "checkpoint_state.json"

    client = get_chroma_client(chroma_dir)

    if clean_rebuild:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass
        if ckpt_state_path.exists():
            ckpt_state_path.unlink()

    processed_count = 0
    if ckpt_state_path.exists():
        try:
            state = json.loads(ckpt_state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CorruptedVectorStoreError(f"Corrupted checkpoint state JSON: {exc}") from exc

        if (
            state.get("embedding_model") != embedding_model
            or state.get("embedding_dimension") != embedding_dim
            or state.get("collection_name") != collection_name
            or state.get("dataset_id") != dataset_id
            or state.get("dataset_split") != dataset_split
            or (source_revision and state.get("source_revision") not in (None, source_revision))
        ):
            raise IncompatibleCheckpointError(
                "Checkpoint metadata does not match current embedding model, collection, or dataset."
            )
        processed_count = int(state.get("processed_count", 0))
        logger.info("Resuming ChromaDB indexing from checkpoint at %d chunks.", processed_count)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    review_counts = load_review_counts(restaurants_path)

    total_chunks = 0
    batches_run = 0
    session_embedded = 0
    session_start = time.monotonic()
    last_chunk_id: Optional[str] = None
    last_batch_norm_ok = True
    batch_chunks: List[Dict[str, Any]] = []
    since_ckpt = 0

    def _save_checkpoint(count: int, last_id: Optional[str]) -> None:
        _atomic_write_json(
            ckpt_state_path,
            {
                "processed_count": count,
                "last_chunk_id": last_id,
                "collection_name": collection_name,
                "embedding_model": embedding_model,
                "embedding_dimension": embedding_dim,
                "dataset_id": dataset_id,
                "dataset_split": dataset_split,
                "source_revision": source_revision,
            },
        )
        gc.collect()

    def _flush_batch(items: List[Dict[str, Any]]) -> None:
        nonlocal processed_count, since_ckpt, batches_run, session_embedded, last_chunk_id, last_batch_norm_ok
        # Sort by text length within the super-batch to minimize BERT attention padding overhead
        ordered_items = sorted(items, key=lambda c: len(c["chunk_text"]))
        texts = [c["chunk_text"] for c in ordered_items]
        vecs = l2_normalize_and_validate(embed_fn(texts), expected_dim=embedding_dim)
        norms = np.linalg.norm(vecs, axis=1)
        last_batch_norm_ok = bool(np.allclose(norms, 1.0, atol=1e-4))

        ids = [str(c["chunk_id"]) for c in ordered_items]
        metadatas = [
            sanitize_chroma_metadata(c, review_count=review_counts.get(str(c["restaurant_id"])))
            for c in ordered_items
        ]

        # Idempotent upsert prevents duplicate records on crash/restart
        collection.upsert(
            ids=ids,
            embeddings=vecs.tolist(),
            documents=texts,
            metadatas=metadatas,
        )

        processed_count += len(ordered_items)
        since_ckpt += len(ordered_items)
        session_embedded += len(ordered_items)
        batches_run += 1
        last_chunk_id = str(items[-1]["chunk_id"])
        elapsed = max(time.monotonic() - session_start, 1e-6)
        rate = session_embedded / elapsed
        logger.info(
            "Indexed %d chunks (session: %d in %.1fs, %.2f chunks/s)",
            processed_count,
            session_embedded,
            elapsed,
            rate,
        )
        del vecs

    with chunks_path.open("r", encoding="utf-8") as in_fh:
        for line_idx, line in enumerate(in_fh):
            if not line.strip():
                continue
            total_chunks += 1
            if line_idx < processed_count:
                continue

            batch_chunks.append(json.loads(line))
            if len(batch_chunks) >= batch_size:
                _flush_batch(batch_chunks)
                batch_chunks.clear()

                if since_ckpt >= checkpoint_every:
                    _save_checkpoint(processed_count, last_chunk_id)
                    since_ckpt = 0

                if stop_after_batches is not None and batches_run >= stop_after_batches:
                    _save_checkpoint(processed_count, last_chunk_id)
                    return {
                        "status": "interrupted_checkpoint_saved",
                        "processed_count": processed_count,
                        "last_chunk_id": last_chunk_id,
                    }

        if total_chunks == 0:
            raise VectorStoreError("Cannot build ChromaDB collection from empty chunks.jsonl.")

        if batch_chunks:
            _flush_batch(batch_chunks)
            batch_chunks.clear()

    final_count = collection.count()
    if final_count != total_chunks:
        raise VectorStoreError(
            f"ChromaDB collection count ({final_count}) != total chunks ({total_chunks})."
        )

    metadata = {
        "vector_db": "ChromaDB",
        "chroma_dir": str(chroma_dir),
        "collection_name": collection_name,
        "similarity_metric": "cosine",
        "embedding_model": embedding_model,
        "embedding_dimension": embedding_dim,
        "total_vectors": final_count,
        "vectors_normalized": last_batch_norm_ok,
        "dataset_id": dataset_id,
        "dataset_split": dataset_split,
        "source_revision": source_revision,
        "last_chunk_id": last_chunk_id,
    }
    _atomic_write_json(vector_store_dir / "index_metadata.json", metadata)
    (vector_store_dir / "indexing_report.md").write_text(
        _render_indexing_markdown(metadata), encoding="utf-8"
    )

    if ckpt_state_path.exists():
        ckpt_state_path.unlink()

    return metadata


def _render_indexing_markdown(meta: Dict[str, Any]) -> str:
    lines = [
        "# VibeFinder Phase 4 ChromaDB Indexing Report",
        "",
        f"- **Vector Database:** `{meta['vector_db']}`",
        f"- **Storage Directory:** `{meta['chroma_dir']}`",
        f"- **Collection Name:** `{meta['collection_name']}`",
        f"- **Similarity Metric:** `{meta['similarity_metric']}`",
        f"- **Embedding Model:** `{meta['embedding_model']}`",
        f"- **Embedding Dimension:** `{meta['embedding_dimension']}`",
        f"- **Total Chunks Indexed:** `{meta['total_vectors']}`",
        f"- **Vectors L2-Normalized:** `{meta['vectors_normalized']}`",
        f"- **Dataset ID:** `{meta['dataset_id']}`",
        f"- **Split:** `{meta['dataset_split']}`",
        f"- **Source Revision:** `{meta['source_revision'] or 'N/A'}`",
    ]
    return "\n".join(lines) + "\n"
