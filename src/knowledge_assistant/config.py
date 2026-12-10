from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from knowledge_assistant.auth.keys import KeyRegistry, KeyRegistryConfigurationError

ChatProviderName = Literal["groq", "ollama"]

EMBEDDING_DIMENSION = 768
EMBED_BATCH_SIZE = 16
INGESTION_ADVISORY_LOCK_KEY = 9_021_001


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(
        default="postgresql://knowledge:knowledge@localhost:5432/knowledge",
        alias="DATABASE_URL",
    )
    ollama_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_URL")
    ollama_embed_model: str = Field(default="nomic-embed-text", alias="OLLAMA_EMBED_MODEL")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RERANKER_MODEL",
    )
    api_key_general: str = Field(default="", alias="API_KEY_GENERAL")
    api_key_hr: str = Field(default="", alias="API_KEY_HR")
    api_key_finance: str = Field(default="", alias="API_KEY_FINANCE")
    api_key_general_revoked: bool = Field(default=False, alias="API_KEY_GENERAL_REVOKED")
    api_key_hr_revoked: bool = Field(default=False, alias="API_KEY_HR_REVOKED")
    api_key_finance_revoked: bool = Field(default=False, alias="API_KEY_FINANCE_REVOKED")
    audit_hmac_secret: str = Field(default="", alias="AUDIT_HMAC_SECRET")
    chat_provider: str = Field(default="", alias="CHAT_PROVIDER")
    chat_model: str = Field(default="", alias="CHAT_MODEL")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    chat_timeout_seconds: float = Field(default=20.0, alias="CHAT_TIMEOUT_SECONDS")
    langsmith_api_key: str = Field(default="", alias="LANGSMITH_API_KEY")
    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    langsmith_project: str = Field(
        default="knowledge-assistant",
        alias="LANGSMITH_PROJECT",
    )

    @field_validator("chat_provider")
    @classmethod
    def normalize_chat_provider(cls, value: str) -> str:
        return value.strip().lower()

    @model_validator(mode="after")
    def validate_chat_settings(self) -> Self:
        if self.chat_provider or self.chat_model:
            if self.chat_provider not in ("groq", "ollama"):
                raise ValueError("CHAT_PROVIDER must be groq or ollama when chat is configured")
            if not self.chat_model.strip():
                raise ValueError("CHAT_MODEL is required when CHAT_PROVIDER is set")
            if self.chat_provider == "groq" and not self.groq_api_key:
                raise ValueError("GROQ_API_KEY is required when CHAT_PROVIDER=groq")
        return self

    @model_validator(mode="after")
    def validate_api_key_registry(self) -> Self:
        try:
            KeyRegistry.from_team_env(
                api_key_general=self.api_key_general,
                api_key_hr=self.api_key_hr,
                api_key_finance=self.api_key_finance,
                api_key_general_revoked=self.api_key_general_revoked,
                api_key_hr_revoked=self.api_key_hr_revoked,
                api_key_finance_revoked=self.api_key_finance_revoked,
            )
        except KeyRegistryConfigurationError as exc:
            raise ValueError(str(exc)) from exc
        return self

    def chat_enabled(self) -> bool:
        return self.chat_provider in ("groq", "ollama") and bool(self.chat_model.strip())

    def resolved_chat_provider(self) -> ChatProviderName:
        if self.chat_provider == "groq":
            return "groq"
        return "ollama"

    def api_key_registry(self) -> KeyRegistry:
        return KeyRegistry.from_team_env(
            api_key_general=self.api_key_general,
            api_key_hr=self.api_key_hr,
            api_key_finance=self.api_key_finance,
            api_key_general_revoked=self.api_key_general_revoked,
            api_key_hr_revoked=self.api_key_hr_revoked,
            api_key_finance_revoked=self.api_key_finance_revoked,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()