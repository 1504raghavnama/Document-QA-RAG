"""Application settings loaded from environment variables / `.env`."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Vercel sets VERCEL=1 in its build and runtime environments
ON_VERCEL = os.environ.get("VERCEL") == "1"


class Settings(BaseSettings):
    # --- Application ---
    app_name: str = Field(default="Document Q&A Assistant", validation_alias="APP_NAME")
    app_version: str = Field(default="0.2.0", validation_alias="APP_VERSION")
    environment: str = Field(default="development", validation_alias="ENVIRONMENT")

    # --- LLM (Gemini) ---
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.7-flash", validation_alias="GEMINI_MODEL")
    # Retries for temporary errors (503 overloaded, 429 rate limit); waits 2s, 4s, 8s, 16s
    gemini_max_retries: int = Field(default=4, validation_alias="GEMINI_MAX_RETRIES")
    gemini_retry_base_delay: float = Field(default=2.0, validation_alias="GEMINI_RETRY_BASE_DELAY")
    # Longest server-requested wait we accept; longer (e.g. daily quota) fails immediately
    gemini_max_retry_wait: float = Field(default=90.0, validation_alias="GEMINI_MAX_RETRY_WAIT")

    # --- Embeddings (Gemini) ---
    embedding_model: str = Field(default="gemini-embedding-001", validation_alias="EMBEDDING_MODEL")
    embedding_dimensions: int = Field(default=768, validation_alias="EMBEDDING_DIMENSIONS")
    embedding_batch_size: int = Field(default=100, validation_alias="EMBEDDING_BATCH_SIZE")
    # Free tier counts every text as a request (100/min); stay a little under it
    embedding_texts_per_minute: int = Field(default=90, validation_alias="EMBEDDING_TEXTS_PER_MINUTE")

    # --- Chunking (sizes are in characters) ---
    chunk_size: int = Field(default=500, validation_alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, validation_alias="CHUNK_OVERLAP")

    # --- Loaders ---
    # DOCX/TXT/MD have no pages: text is grouped into sections of about this many characters
    text_page_chars: int = Field(default=3000, validation_alias="TEXT_PAGE_CHARS")

    # --- OCR (scanned PDFs, needs the Tesseract program installed) ---
    ocr_enabled: bool = Field(default=True, validation_alias="OCR_ENABLED")
    # auto = Tesseract if installed, else Gemini vision (used on Vercel, which has no Tesseract)
    ocr_engine: Literal["auto", "tesseract", "gemini"] = Field(default="auto", validation_alias="OCR_ENGINE")
    # Gemini OCR costs one API call per page, so large scanned files are refused above this
    ocr_max_gemini_pages: int = Field(default=10, validation_alias="OCR_MAX_GEMINI_PAGES")
    ocr_language: str = Field(default="eng", validation_alias="OCR_LANGUAGE")
    ocr_dpi: int = Field(default=300, validation_alias="OCR_DPI")
    # Pages with fewer text-layer characters than this are OCR'd
    ocr_min_chars: int = Field(default=10, validation_alias="OCR_MIN_CHARS")
    # Full path to tesseract(.exe) if it is not on PATH
    tesseract_cmd: str = Field(default="", validation_alias="TESSERACT_CMD")

    # --- Storage ---
    # On Vercel only /tmp is writable
    data_dir: Path = Field(default_factory=lambda: Path("/tmp/data" if ON_VERCEL else "data"), validation_alias="DATA_DIR")
    collection_name: str = Field(default="documents", validation_alias="COLLECTION_NAME")
    # Vercel rejects request bodies over 4.5 MB
    max_upload_mb: float = Field(default_factory=lambda: 4.0 if ON_VERCEL else 20.0, validation_alias="MAX_UPLOAD_MB")

    # --- Vector database: Qdrant Cloud when QDRANT_URL is set, else local files in DATA_DIR/qdrant ---
    qdrant_url: str = Field(default="", validation_alias="QDRANT_URL")
    qdrant_api_key: str = Field(default="", validation_alias="QDRANT_API_KEY")
    # --- Or Upstash Vector (free without a card; Vercel's Upstash integration sets both) ---
    upstash_vector_url: str = Field(default="", validation_alias="UPSTASH_VECTOR_REST_URL")
    upstash_vector_token: str = Field(default="", validation_alias="UPSTASH_VECTOR_REST_TOKEN")

    # --- Public demo mode ---
    # Each browser gets a private library (+ shared sample documents).
    # Default: on when deployed (Vercel) or using Qdrant Cloud, so a shared cloud index is never
    # exposed as one open library. Set MULTI_USER explicitly to override.
    multi_user: bool = Field(default=False, validation_alias="MULTI_USER")
    upload_ttl_hours: float = Field(default=24, validation_alias="UPLOAD_TTL_HOURS")
    ask_limit_per_hour: int = Field(default=30, validation_alias="ASK_LIMIT_PER_HOUR")
    upload_limit_per_hour: int = Field(default=5, validation_alias="UPLOAD_LIMIT_PER_HOUR")
    # Protects the shared Gemini quota across all visitors (per server instance)
    daily_ask_limit: int = Field(default=300, validation_alias="DAILY_ASK_LIMIT")
    daily_upload_limit: int = Field(default=50, validation_alias="DAILY_UPLOAD_LIMIT")
    # Each passage costs an embedding call: refuse demo uploads that would need more (0 = no limit)
    max_chunks_per_upload: int = Field(default=300, validation_alias="MAX_CHUNKS_PER_UPLOAD")
    # Index the small bundled samples (demo/samples/) when the demo has no samples yet
    auto_seed_samples: bool = Field(default=True, validation_alias="AUTO_SEED_SAMPLES")
    # Vercel cron sends "Authorization: Bearer <CRON_SECRET>" to the maintenance endpoint
    cron_secret: str = Field(default="", validation_alias="CRON_SECRET")

    # --- Retrieval ---
    top_k: int = Field(default=5, validation_alias="TOP_K")
    # Chunks below this cosine similarity are treated as irrelevant
    min_similarity: float = Field(default=0.6, validation_alias="MIN_SIMILARITY")
    # "hybrid" = vector + BM25 keyword search fused with RRF; "dense" = vector only
    retrieval_mode: Literal["dense", "hybrid"] = Field(default="hybrid", validation_alias="RETRIEVAL_MODE")
    # Candidates gathered from each search before fusion / reranking
    candidate_pool: int = Field(default=20, validation_alias="CANDIDATE_POOL")
    # Hybrid gate: also keep chunks containing at least this share of the question's terms
    min_keyword_coverage: float = Field(default=0.5, validation_alias="MIN_KEYWORD_COVERAGE")
    # Extra Gemini call per question that reorders candidates by relevance
    rerank_enabled: bool = Field(default=False, validation_alias="RERANK_ENABLED")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @model_validator(mode="after")
    def _default_multi_user(self) -> "Settings":
        if "multi_user" not in self.model_fields_set:
            self.multi_user = ON_VERCEL or self.uses_cloud_index
        return self

    @property
    def uses_cloud_index(self) -> bool:
        return bool(self.qdrant_url or self.upstash_vector_url)

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def qdrant_dir(self) -> Path:
        return self.data_dir / "qdrant"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read once per process)."""
    return Settings()


# Module-level shortcut used across the codebase
settings = get_settings()
