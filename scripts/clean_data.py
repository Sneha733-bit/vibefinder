"""Offline CLI script to run Phase 2 cleaning on the cached Hugging Face dataset.

Usage:
    python -m scripts.clean_data
"""

import logging
from pathlib import Path
from typing import Any, Dict, Iterator

from app.services.data_cleaner import clean_dataset_records
from app.services.dataset_loader import load_hf_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CLEANED_DIR = Path("data/processed/cleaned")


def _iter_dataset_rows(ds: Any, batch_size: int = 2000) -> Iterator[Dict[str, Any]]:
    """Yield rows from a Hugging Face Dataset in memory-efficient batches."""
    columns = list(ds.column_names)
    total = len(ds)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = ds[start:end]
        for idx in range(end - start):
            yield {col: batch[col][idx] for col in columns}


def main() -> None:
    """Load cached Hugging Face dataset and write Phase 2 cleaned artifacts."""
    load_result = load_hf_dataset()
    report = clean_dataset_records(
        records=_iter_dataset_rows(load_result.dataset),
        output_dir=DEFAULT_CLEANED_DIR,
        dataset_id=load_result.dataset_id,
        split=load_result.split,
        revision=load_result.revision,
    )
    logger.info(
        "Cleaning complete: %d rows -> %d restaurants, %d unique reviews",
        report["original_row_count"],
        report["cleaned_restaurant_count"],
        report["cleaned_review_count"],
    )


if __name__ == "__main__":
    main()
