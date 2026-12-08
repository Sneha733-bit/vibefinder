"""Programmatic Hugging Face dataset loader for VibeFinder (Phase 1).

Fetches the configured dataset and split from Hugging Face with reproducible
project-managed caching. Never falls back to legacy local CSV files.
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class DatasetLoadError(Exception):
    """Base exception for Hugging Face dataset loading failures."""


class DatasetNotFoundError(DatasetLoadError):
    """Raised when the configured Hugging Face dataset ID cannot be found."""


class DatasetSplitNotFoundError(DatasetLoadError):
    """Raised when the requested split does not exist in the dataset."""


class DatasetNetworkError(DatasetLoadError):
    """Raised when a network or timeout error occurs while fetching from Hugging Face."""


class DatasetEmptyError(DatasetLoadError):
    """Raised when the loaded dataset split contains zero rows."""


@dataclass
class DatasetLoadResult:
    """Container for a loaded Hugging Face dataset and its provenance metadata."""

    dataset: Any
    dataset_id: str
    split: str
    cache_dir: str
    num_rows: int
    column_names: List[str]
    features: Dict[str, str]
    revision: Optional[str] = None
    version: Optional[str] = None


def _extract_provenance(ds: Any) -> tuple[Optional[str], Optional[str]]:
    """Extract revision and version strings from a loaded Hugging Face dataset if present."""
    info = getattr(ds, "info", None)
    if info is None:
        return None, None

    version_obj = getattr(info, "version", None)
    version = str(version_obj) if version_obj is not None else None

    revision: Optional[str] = None
    checksums = getattr(info, "download_checksums", None)
    if isinstance(checksums, dict):
        for key in checksums:
            if "@" in key:
                after_at = key.split("@", 1)[1]
                revision = after_at.split("/", 1)[0]
                break
    return revision, version


def load_hf_dataset(
    dataset_id: Optional[str] = None,
    split: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> DatasetLoadResult:
    """Load the configured Hugging Face dataset split using reproducible caching.

    Never substitutes another dataset or falls back to local CSV files.
    """
    resolved_settings = settings or get_settings()
    resolved_id = (dataset_id or resolved_settings.DATASET_ID).strip()
    resolved_split = (split or resolved_settings.DATASET_SPLIT).strip()
    resolved_revision = revision if revision is not None else resolved_settings.DATASET_REVISION
    resolved_cache_dir = cache_dir or resolved_settings.DATASET_CACHE_DIR

    if not resolved_id:
        raise DatasetNotFoundError("Dataset ID must not be empty.")
    if not resolved_split:
        raise DatasetSplitNotFoundError("Dataset split must not be empty.")

    cache_path = Path(resolved_cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", str(cache_path / "hub"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    logger.info(
        "Loading Hugging Face dataset '%s' (split='%s', cache_dir='%s')",
        resolved_id,
        resolved_split,
        cache_path,
    )

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise DatasetLoadError(
            "The 'datasets' library is required for Phase 1 dataset loading. "
            "Install it via `pip install -r requirements-dev.txt`."
        ) from exc

    try:
        load_kwargs: Dict[str, Any] = {
            "split": resolved_split,
            "cache_dir": str(cache_path),
        }
        if resolved_revision:
            load_kwargs["revision"] = resolved_revision
        ds = load_dataset(resolved_id, **load_kwargs)
    except (ConnectionError, TimeoutError) as exc:
        logger.error("Network error loading dataset '%s': %s", resolved_id, exc)
        raise DatasetNetworkError(
            f"Network error while fetching '{resolved_id}' ({resolved_split}): {exc}"
        ) from exc
    except FileNotFoundError as exc:
        logger.error("Dataset '%s' not found: %s", resolved_id, exc)
        raise DatasetNotFoundError(
            f"Dataset '{resolved_id}' could not be found on Hugging Face: {exc}"
        ) from exc
    except ValueError as exc:
        msg = str(exc)
        if "split" in msg.lower():
            logger.error("Split '%s' not found in '%s': %s", resolved_split, resolved_id, exc)
            raise DatasetSplitNotFoundError(
                f"Split '{resolved_split}' not found for dataset '{resolved_id}': {exc}"
            ) from exc
        logger.error("Invalid dataset configuration for '%s': %s", resolved_id, exc)
        raise DatasetLoadError(
            f"Failed to load dataset '{resolved_id}' ({resolved_split}): {exc}"
        ) from exc
    except Exception as exc:
        exc_name = type(exc).__name__.lower()
        msg_lower = str(exc).lower()
        if any(tok in exc_name or tok in msg_lower for tok in ("connection", "timeout", "network", "offline")):
            logger.error("Network failure loading '%s': %s", resolved_id, exc)
            raise DatasetNetworkError(
                f"Network failure while fetching '{resolved_id}': {exc}"
            ) from exc
        if "not found" in msg_lower or "doesn't exist" in msg_lower or "404" in msg_lower:
            logger.error("Dataset '%s' not found: %s", resolved_id, exc)
            raise DatasetNotFoundError(
                f"Dataset '{resolved_id}' not found: {exc}"
            ) from exc
        logger.error("Unexpected error loading '%s': %s", resolved_id, exc)
        raise DatasetLoadError(
            f"Unexpected error loading '{resolved_id}' ({resolved_split}): {exc}"
        ) from exc

    num_rows = len(ds)
    if num_rows == 0:
        raise DatasetEmptyError(
            f"Dataset '{resolved_id}' (split='{resolved_split}') returned 0 rows."
        )

    column_names = list(getattr(ds, "column_names", []))
    raw_features = getattr(ds, "features", {}) or {}
    features = {str(col): str(feat) for col, feat in raw_features.items()}
    revision, version = _extract_provenance(ds)

    logger.info(
        "Loaded dataset '%s' (split='%s'): %d rows, %d columns",
        resolved_id,
        resolved_split,
        num_rows,
        len(column_names),
    )

    return DatasetLoadResult(
        dataset=ds,
        dataset_id=resolved_id,
        split=resolved_split,
        cache_dir=str(cache_path),
        num_rows=num_rows,
        column_names=column_names,
        features=features,
        revision=revision,
        version=version,
    )
