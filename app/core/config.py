"""Application configuration loaded from environment variables."""

from functools import lru_cache
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings.

    Every value can be overridden with an environment variable of the same
    name (case-insensitive) or through a ``.env`` file.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Application ---
    app_name: str = "Conversational RAG with Interview Booking"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"
    log_json: bool = True

    # --- PostgreSQL ---
    database_url: str = "postgresql+asyncpg://palmmind:palmmind@localhost:5432/palmmind"
    database_echo: bool = False
    database_pool_size: int = Field(default=5, ge=1)
    database_max_overflow: int = Field(default=10, ge=0)

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"
    redis_socket_timeout_seconds: float = Field(default=3.0, gt=0)
    chat_history_ttl_seconds: int = Field(default=86_400, ge=60)
    chat_max_messages: int = Field(default=20, ge=2)
    chat_history_window: int = Field(default=10, ge=2)

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "document_chunks"
    qdrant_timeout_seconds: int = Field(default=10, ge=1)
    qdrant_upsert_batch_size: int = Field(default=128, ge=1)

    # --- Embeddings ---
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = Field(default=384, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1)
    embedding_device: str = "cpu"

    # --- LLM (Google Gemini) ---
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_retry_backoff_seconds: float = Field(default=1.0, ge=0)

    # --- Ingestion ---
    max_upload_size_mb: int = Field(default=10, ge=1, le=100)
    default_chunk_size: int = Field(default=500, ge=50)
    default_chunk_overlap: int = Field(default=50, ge=0)
    max_chunk_size: int = Field(default=2000, ge=100)

    # --- Retrieval ---
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_score_threshold: float = Field(default=0.35, ge=-1.0, le=1.0)

    # --- Booking ---
    default_timezone: str = "Asia/Kathmandu"
    interview_slot_minutes: int = Field(default=30, ge=5, le=240)
    business_hours_start: int = Field(default=9, ge=0, le=23)
    business_hours_end: int = Field(default=18, ge=1, le=24)
    booking_max_days_ahead: int = Field(default=90, ge=1)

    @field_validator("default_timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        ZoneInfo(value)  # raises ZoneInfoNotFoundError for unknown zones
        return value

    @model_validator(mode="after")
    def _validate_ranges(self) -> "Settings":
        if self.default_chunk_overlap >= self.default_chunk_size:
            raise ValueError("DEFAULT_CHUNK_OVERLAP must be smaller than DEFAULT_CHUNK_SIZE")
        if self.business_hours_start >= self.business_hours_end:
            raise ValueError("BUSINESS_HOURS_START must be before BUSINESS_HOURS_END")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum accepted upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def timezone(self) -> ZoneInfo:
        """Default timezone used to interpret interview dates and times."""
        return ZoneInfo(self.default_timezone)

    @property
    def embedding_model_short_name(self) -> str:
        """Model name without the organisation prefix (e.g. ``all-MiniLM-L6-v2``)."""
        return self.embedding_model_name.rsplit("/", 1)[-1]


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings instance."""
    return Settings()
