"""CPU-friendly FastEmbed service for VibeFinder (Phase 4).

Uses `BAAI/bge-small-en-v1.5` (384-dim) via ONNX Runtime without PyTorch.
Lazy-loaded on demand so ordinary API startup stays lightweight.
"""

import logging
import os
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EXPECTED_EMBEDDING_DIM = 384


class EmbeddingError(Exception):
    """Raised when embedding generation or vector validation fails."""


def l2_normalize_and_validate(
    vectors: np.ndarray,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
) -> np.ndarray:
    """Convert to float32, validate shape/finiteness, and L2-normalize rows."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise EmbeddingError(f"Expected 2D embedding array, got shape {arr.shape}.")
    if arr.shape[1] != expected_dim:
        raise EmbeddingError(
            f"Expected embedding dimension {expected_dim}, got {arr.shape[1]}."
        )
    if not np.isfinite(arr).all():
        raise EmbeddingError("Embedding array contains NaN or Inf values.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise EmbeddingError("Zero-norm embedding vector encountered.")

    normalized = (arr / norms).astype(np.float32, copy=False)
    return normalized


class EmbeddingService:
    """Lazy-loading wrapper around FastEmbed TextEmbedding."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        expected_dim: int = EXPECTED_EMBEDDING_DIM,
        cache_dir: Optional[str] = None,
        threads: Optional[int] = None,
    ) -> None:
        self.model_name = model_name
        self.expected_dim = expected_dim
        self.cache_dir = cache_dir
        self.threads = threads
        self._model = None

    def _get_model(self):
        """Lazily initialize FastEmbed model on first use."""
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise EmbeddingError(
                    "fastembed is not installed. Run `pip install -r requirements.txt`."
                ) from exc

            logger.info("Loading FastEmbed model '%s'...", self.model_name)
            kwargs = {"model_name": self.model_name}
            if self.cache_dir:
                kwargs["cache_dir"] = self.cache_dir
            if self.threads is not None:
                kwargs["threads"] = self.threads
            try:
                self._model = TextEmbedding(**kwargs)
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def embed_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Generate L2-normalized float32 embeddings for a sequence of texts."""
        if not texts:
            raise EmbeddingError("Cannot embed an empty sequence of texts.")

        cleaned = [str(t).strip() for t in texts]
        if any(not t for t in cleaned):
            raise EmbeddingError("Cannot embed blank text entries.")

        model = self._get_model()
        try:
            raw_vecs = list(model.embed(cleaned, batch_size=batch_size))
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

        arr = np.vstack(raw_vecs) if len(raw_vecs) > 0 else np.empty((0, self.expected_dim), dtype=np.float32)
        return l2_normalize_and_validate(arr, expected_dim=self.expected_dim)
