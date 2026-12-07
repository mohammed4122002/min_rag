from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    APP_NAME: str
    APP_VERSION: str
    AUTH_REQUIRED: bool = True
    PROJECT_ADMIN_KEY: str | None = None
    AUTH_ATTEMPTS_PER_IP: int = Field(default=120, gt=0)
    RATE_LIMIT_REQUESTS: int = Field(default=60, gt=0)
    RATE_LIMIT_WINDOW_SECONDS: int = Field(default=60, gt=0)
    PROJECT_CREATE_REQUESTS: int = Field(default=5, gt=0)
    PROJECT_CREATE_WINDOW_SECONDS: int = Field(default=3600, gt=0)

    OPENAI_API_KEY: str | None = None
    OPENAI_MODEL: str = "gpt-6.2-sol"
    OPENAI_MAX_OUTPUT_TOKENS: int = Field(default=800, gt=0)

    FILE_ALLOWED_TYPES: list[str]
    FILE_MAX_SIZE: int = Field(gt=0)
    FILE_DEFAULT_CHUNK_SIZE: int = Field(gt=0)

    MONGODB_URL: str
    MONGODB_DATABASE: str

    EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    EMBEDDING_DIMENSIONS: int = Field(default=384, gt=0)
    EMBEDDING_BATCH_SIZE: int = Field(default=64, gt=0)
    EMBEDDING_MAX_TOKENS: int = Field(default=128, gt=0)
    QDRANT_URL: str = "http://127.0.0.1:6333"
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION_NAME: str = "document_chunks_v1"


def get_settings() -> Settings:
    return Settings()
