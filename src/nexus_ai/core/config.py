"""Typed application settings. Every value can be overridden by env var or `.env`."""

from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEV_JWT_SECRET = "dev-only-insecure-secret-change-me-before-deploying"  # noqa: S105


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    APP_NAME: str = "NEXUS AI"
    APP_VERSION: str = "1.0.0"
    APP_ENV: Literal["development", "test", "production"] = "development"
    API_V1_PREFIX: str = "/api/v1"
    CORS_ORIGINS: str = "http://localhost:5173"
    METRICS_TOKEN: str = ""
    WEB_DIST: str = "apps/web/dist"

    # Database
    DATABASE_URL: str = "sqlite:///storage/nexus.db"
    AUTO_CREATE_SCHEMA: bool = True

    # Identity
    JWT_SECRET: str = DEV_JWT_SECRET
    ACCESS_TOKEN_MINUTES: int = 30
    ALLOW_ORG_REGISTRATION: bool = True
    LOGIN_ATTEMPTS_PER_MINUTE: int = 10
    API_REQUESTS_PER_MINUTE: int = 120

    # Object storage
    STORAGE_BACKEND: Literal["local", "minio"] = "local"
    STORAGE_DIR: str = "storage/objects"
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = ""
    MINIO_SECRET_KEY: str = ""
    MINIO_BUCKET: str = "nexus-documents"
    MINIO_SECURE: bool = False

    # Ingestion
    MAX_UPLOAD_SIZE_MB: int = 20
    MAX_PDF_PAGES: int = 500
    OCR_ENABLED: bool = True
    TESSERACT_CMD: str = ""
    CHUNK_SIZE_TOKENS: int = 400
    CHUNK_OVERLAP_TOKENS: int = 60
    AUTO_ACTIVATE: bool = True
    INLINE_WORKER: bool = True
    JOB_MAX_ATTEMPTS: int = 3
    JOB_BACKOFF_SECONDS: float = 2.0
    JOB_LOCK_TIMEOUT_SECONDS: int = 600

    # Retrieval
    EMBEDDING_PROVIDER: Literal["hash", "sentence-transformers"] = "hash"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DEVICE: str = "auto"
    EMBEDDING_BATCH_SIZE: int = 16
    HASH_EMBEDDING_DIM: int = 384
    RERANKER_PROVIDER: Literal["lexical", "cross-encoder", "none"] = "lexical"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    QDRANT_URL: str = ""
    QDRANT_API_KEY: str = ""
    QDRANT_PATH: str = "storage/qdrant"
    QDRANT_COLLECTION: str = "nexus_chunks"
    QDRANT_TIMEOUT_SECONDS: int = 5
    GRAPH_EXPANSION: bool = True

    # Cache
    CACHE_ENABLED: bool = True
    REDIS_URL: str = ""
    CACHE_TTL_SECONDS: int = 600
    SEMANTIC_CACHE_ENABLED: bool = True
    SEMANTIC_CACHE_THRESHOLD: float = 0.92

    # LLM gateway
    LLM_PROVIDERS: str = "groq,ollama,huggingface"
    GROQ_API_KEY: str = ""
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_SMALL_MODEL: str = "openai/gpt-oss-20b"
    GROQ_LARGE_MODEL: str = "openai/gpt-oss-120b"
    OLLAMA_BASE_URL: str = ""
    OLLAMA_MODEL: str = "llama3.2:3b"
    HF_API_KEY: str = ""
    HF_BASE_URL: str = "https://router.huggingface.co/v1"
    HF_MODEL: str = "openai/gpt-oss-20b"
    LLM_TIMEOUT_SECONDS: float = 30.0
    LLM_MAX_RETRIES: int = 2
    LLM_CIRCUIT_FAILURES: int = 3
    LLM_CIRCUIT_RESET_SECONDS: float = 30.0
    LLM_PRICING_JSON: str = "{}"
    LLM_GATEWAY_URL: str = ""
    GATEWAY_API_KEY: str = ""
    TENANT_LLM_REQUESTS_PER_MINUTE: int = 60
    TENANT_DAILY_TOKEN_BUDGET: int = 500_000

    # Agent budgets
    AGENT_MAX_RETRIEVAL_ATTEMPTS: int = 2
    AGENT_MAX_LLM_CALLS: int = 8
    AGENT_TIMEOUT_SECONDS: float = 60.0
    EVIDENCE_MIN_COVERAGE: float = 0.5

    # Tools / MCP
    TOOLS_ENABLED: bool = True
    HR_DATA_FILE: str = "storage/hr_directory.json"
    HR_LEDGER_FILE: str = "storage/hr_ledger.jsonl"

    # Observability
    OTEL_EXPORTER_OTLP_ENDPOINT: str = ""

    @model_validator(mode="after")
    def _production_safety(self) -> "Settings":
        if self.APP_ENV == "production":
            if self.JWT_SECRET == DEV_JWT_SECRET or len(self.JWT_SECRET) < 32:
                raise ValueError("Set a unique JWT_SECRET of at least 32 characters")
            if self.LLM_GATEWAY_URL and len(self.GATEWAY_API_KEY) < 24:
                raise ValueError("Set GATEWAY_API_KEY (24+ characters)")
        if self.CHUNK_OVERLAP_TOKENS >= self.CHUNK_SIZE_TOKENS:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
