from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    database_url: str = Field(
        default="postgresql://postgres:2505@localhost:5432/helpdesk",
        validation_alias=AliasChoices("DATABASE_URL", "database_url"),
    )
    openrouter_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("OPENROUTER_API_KEY", "openrouter_api_key"),
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias=AliasChoices("OPENROUTER_BASE_URL", "OPENAI_API_BASE", "openrouter_base_url"),
    )
    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY", "gemini_api_key"),
    )
    groq_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GROQ_API_KEY", "groq_api_key"),
    )

    llm_model: str = Field(default="qwen/qwen3.8-27b")
    embedding_model: str = Field(default="gemini-embedding-2-001")
    embedding_dimensions: int = Field(default=768)
    stt_model: str = Field(default="whisper-large-v3-turbo")
    tts_model: str = Field(default="fish-audio/s3-pro:free")

    monday_api_key: str | None = Field(default=None)
    monday_board_id: str | None = Field(default=None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
