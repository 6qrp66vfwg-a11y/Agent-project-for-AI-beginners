from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or ``.env``."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "AI Presales Solution Agent"
    app_env: Literal["local", "test", "staging", "production"] = "local"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: str = "INFO"

    llm_provider: Literal["mock", "openai", "litellm"] = "mock"
    model_name: str = "gpt-5.6-terra"
    openai_api_key: SecretStr | None = None
    llm_timeout_seconds: float = 60.0

    trace_enabled: bool = True
    trace_include_content: bool = False
    trace_dir: Path = Field(default=PROJECT_ROOT / "artifacts" / "traces")
    max_input_chars: int = 12_000
    knowledge_dir: Path = Field(default=PROJECT_ROOT / "knowledge")
    retrieval_top_k: int = 5
    sparse_weight: float = 0.55
    dense_weight: float = 0.45


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
