from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
   APP_NAME: str = "NEXUS AI"
   APP_VERSION: str = "0.1.0"
   APP_ENV: str = "development"
   DEBUG: bool = True


   API_V1_PREFIX: str = "/api/v1"

   model_config = SettingsConfigDict(
      env_file=".env",
      env_file_encoding="utf-8",
      case_sensitive=False,
      extra="ignore",
   )
   UPLOAD_DIR: str = "storage/documents"
   METADATA_DIR: str = "storage/metadata"

   TESSERACT_CMD: str = (
      r"C:\Program Files\Tesseract-OCR\tesseract.exe"
   )

   MAX_UPLOAD_SIZE_MB: int = 20

   EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
   EMBEDDING_DEVICE: str = "auto"
   EMBEDDING_BATCH_SIZE: int = 16

   QDRANT_PATH: str = "storage/qdrant"
   QDRANT_COLLECTION: str = "nexus_documents"


@lru_cache
def get_settings() -> Settings:
   return Settings()