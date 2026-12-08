"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Optional

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for VibeFinder."""

    APP_NAME: str = "VibeFinder"
    APP_VERSION: str = "0.1.0"
    APP_ENV: str = "development"

    # Optional at Phase 0 / startup; required later when Groq generation is enabled.
    GROQ_API_KEY: Optional[SecretStr] = None
    GROQ_MODEL: str = "openai/gpt-oss-20b"
    GROQ_TIMEOUT_SECONDS: float = 15.0

    # Primary Hugging Face dataset configuration
    DATASET_ID: str = "ManikaSaini/zomato-restaurant-recommendation"
    DATASET_SPLIT: str = "train"
    DATASET_REVISION: Optional[str] = "refs/convert/parquet"
    DATASET_CACHE_DIR: str = "data/raw/hf_cache"

    # Persistent ChromaDB vector store configuration
    CHROMA_DB_DIR: str = "data/vector_store/chroma_db"
    CHROMA_COLLECTION_NAME: str = "vibefinder_restaurants"

    # Phase 7 Guardrails & Feature Thresholds (calibrated empirically in Phase 9)
    SIMILARITY_THRESHOLD: float = 0.35
    HIDDEN_GEM_MAX_REVIEWS: int = 15
    HIDDEN_GEM_MIN_RATING: float = 3.8
    HIDDEN_GEM_MIN_SIMILARITY: float = 0.40

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def is_groq_configured(self) -> bool:
        """Return True when a non-placeholder Groq API key is present."""
        if self.GROQ_API_KEY is None:
            return False
        raw = self.GROQ_API_KEY.get_secret_value().strip()
        return bool(raw) and raw != "your_groq_api_key_here"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
