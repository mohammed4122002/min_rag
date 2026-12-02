from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    APP_NAME: str
    APP_VERSION: str
    OPENAI_API_KEY: str

    FILE_ALLOWED_TYPES: list[str]
    FILE_MAX_SIZE: int = Field(gt=0)
    FILE_DEFAULT_CHUNK_SIZE: int = Field(gt=0)

    MONGODB_URL: str
    MONGODB_DATABASE: str


def get_settings() -> Settings:
    return Settings()
