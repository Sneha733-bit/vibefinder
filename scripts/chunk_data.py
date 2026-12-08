"""Offline CLI script to run Phase 3 chunking on Phase 2 cleaned artifacts.

Usage:
    python -m scripts.chunk_data
"""

import logging
from pathlib import Path

from app.config import get_settings
from app.services.chunker import generate_chunks_from_files

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CLEANED_DIR = Path("data/processed/cleaned")
CHUNKS_DIR = Path("data/processed/chunks")


def main() -> None:
    """Generate Phase 3 chunks and stats from Phase 2 cleaned JSONL files."""
    settings = get_settings()
    stats = generate_chunks_from_files(
        restaurants_path=CLEANED_DIR / "restaurants_cleaned.jsonl",
        reviews_path=CLEANED_DIR / "reviews_cleaned.jsonl",
        output_dir=CHUNKS_DIR,
        dataset_id=settings.DATASET_ID,
        split=settings.DATASET_SPLIT,
    )
    logger.info(
        "Chunking complete: %d restaurant chunks + %d review chunks = %d total chunks",
        stats["total_restaurant_chunks"],
        stats["total_review_chunks"],
        stats["total_chunks"],
    )


if __name__ == "__main__":
    main()
