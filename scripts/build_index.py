"""Offline CLI script to build Phase 4 ChromaDB collection and SQLite metadata DB.

Usage:
    python -m scripts.build_index
    python -m scripts.build_index --rebuild
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

from app.config import get_settings
from app.services.embedding_service import (
    DEFAULT_EMBEDDING_MODEL,
    EXPECTED_EMBEDDING_DIM,
    EmbeddingService,
)
from app.services.vector_store import build_sqlite_metadata, build_vector_store

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CHUNKS_PATH = Path("data/processed/chunks/chunks.jsonl")
RESTAURANTS_PATH = Path("data/processed/cleaned/restaurants_cleaned.jsonl")
INSPECTION_PATH = Path("data/processed/dataset_inspection.json")
VECTOR_STORE_DIR = Path("data/vector_store")
SQLITE_DB_PATH = Path("data/processed/vibefinder.db")


def _read_source_revision(inspection_path: Path) -> Optional[str]:
    if inspection_path.exists():
        data = json.loads(inspection_path.read_text(encoding="utf-8"))
        return data.get("revision")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VibeFinder ChromaDB index and SQLite DB.")
    parser.add_argument("--rebuild", action="store_true", help="Delete existing collection/checkpoint and rebuild.")
    parser.add_argument("--batch-size", type=int, default=512, help="ChromaDB upsert super-batch size.")
    parser.add_argument("--embed-batch-size", type=int, default=64, help="FastEmbed internal ONNX batch size.")
    parser.add_argument("--checkpoint-every", type=int, default=2048, help="Save checkpoint every N chunks.")
    parser.add_argument("--threads", type=int, default=16, help="ONNX Runtime CPU threads for FastEmbed.")
    args = parser.parse_args()

    settings = get_settings()
    revision = _read_source_revision(INSPECTION_PATH)
    embedder = EmbeddingService(
        model_name=DEFAULT_EMBEDDING_MODEL,
        expected_dim=EXPECTED_EMBEDDING_DIM,
        cache_dir="data/raw/fastembed_cache",
        threads=args.threads,
    )

    metadata = build_vector_store(
        chunks_path=CHUNKS_PATH,
        vector_store_dir=VECTOR_STORE_DIR,
        embed_fn=lambda texts: embedder.embed_texts(texts, batch_size=args.embed_batch_size),
        restaurants_path=RESTAURANTS_PATH,
        collection_name=settings.CHROMA_COLLECTION_NAME,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        embedding_dim=EXPECTED_EMBEDDING_DIM,
        dataset_id=settings.DATASET_ID,
        dataset_split=settings.DATASET_SPLIT,
        source_revision=revision,
        batch_size=args.batch_size,
        checkpoint_every=args.checkpoint_every,
        clean_rebuild=args.rebuild,
    )
    logger.info("ChromaDB build complete: %s", metadata)

    sqlite_counts = build_sqlite_metadata(
        restaurants_path=RESTAURANTS_PATH,
        chunks_path=CHUNKS_PATH,
        db_path=SQLITE_DB_PATH,
    )
    logger.info("SQLite metadata build complete: %s", sqlite_counts)


if __name__ == "__main__":
    main()
