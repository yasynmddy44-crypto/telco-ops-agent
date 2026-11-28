from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["avalai", "liara", "groq", "gemini", "openrouter"]

PROVIDER_PRESETS: dict[ProviderName, dict[str, str]] = {
    "avalai": {
        "base_url": "https://api.avalai.ir/v1",
        "model": "gpt-4o-mini",
    },
    "liara": {
        "base_url": "https://ai.liara.ir/api/v1",
        "model": "openai/gpt-4o-mini",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.8-flash",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    },
}


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: ProviderName = "groq"
    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_model: str | None = None

    fallback_provider: ProviderName | None = None
    fallback_api_key: str = ""
    fallback_base_url: str | None = None
    fallback_model: str | None = None

    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 3

    def resolved_base_url(self) -> str:
        if self.llm_base_url:
            return self.llm_base_url
        return PROVIDER_PRESETS[self.llm_provider]["base_url"]

    def resolved_model(self) -> str:
        if self.llm_model:
            return self.llm_model
        return PROVIDER_PRESETS[self.llm_provider]["model"]

    def resolved_fallback_base_url(self) -> str | None:
        if self.fallback_base_url:
            return self.fallback_base_url
        if self.fallback_provider is not None:
            return PROVIDER_PRESETS[self.fallback_provider]["base_url"]
        return None

    def resolved_fallback_model(self) -> str | None:
        if self.fallback_model:
            return self.fallback_model
        if self.fallback_provider is not None:
            return PROVIDER_PRESETS[self.fallback_provider]["model"]
        return None
