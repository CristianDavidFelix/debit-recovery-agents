"""Application settings, loaded from environment variables and an optional ``.env`` file.

Design notes:
- No model name is hard-coded here. ``LLM_MODEL`` / ``EMBEDDINGS_MODEL`` come from the
  environment (see ``.env.example``); they are only required when ``DEMO_MODE`` is off.
- API keys are typed as ``SecretStr`` so they are never printed by accident
  (``repr(settings)`` shows ``'**********'``).
- ``DEMO_MODE`` defaults to ``True`` so a fresh clone runs without any key.
"""

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["google_genai", "openai"]

# Name of the environment variable that holds each provider's API key.
_PROVIDER_KEY_ENV: dict[str, str] = {
    "google_genai": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class Settings(BaseSettings):
    """Typed view of the process configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # the .env may contain variables for other tools (e.g. LangSmith)
        # "GOOGLE_API_KEY=" (empty) means "not set", not "an empty key": otherwise an
        # empty key would pass the fail-fast check below.
        env_ignore_empty=True,
    )

    demo_mode: bool = True

    llm_provider: LLMProvider = "google_genai"
    llm_model: str | None = None
    embeddings_model: str | None = None
    llm_temperature: float = 0.0
    # Client-side throttle for the chat model, below the provider's quota so a batch
    # (evals, a backlog of calls) waits instead of failing with 429. Gemini's free
    # tier for flash-lite allows 15 requests/minute; 12 leaves headroom.
    llm_requests_per_minute: float = Field(default=12, gt=0)

    google_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    database_path: Path = Path("data/debit_recovery.db")
    # Conversation state (LangGraph checkpoints), including actions waiting for approval.
    # A separate file: reseeding the business data does not touch conversations.
    checkpoint_db_path: Path = Path("data/checkpoints.db")
    # "Today" for date windows such as "last 3 months". None = the real date.
    # The synthetic data ends on 2026-11-30, so .env.example pins that date.
    as_of_date: date | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- HTTP API
    # Required in the X-API-Key header of every endpoint except /health and the
    # webhook. Unset = open API (fine on localhost; a warning is logged at startup).
    api_auth_key: SecretStr | None = None
    # Shared secret that signs /webhooks/call-completed requests (HMAC-SHA256).
    # Unset = the webhook is disabled (503): it never accepts unsigned calls.
    webhook_secret: SecretStr | None = None
    webhook_tolerance_seconds: int = Field(default=300, ge=1)  # replay window

    # --- Streamlit UI: where the API is (the UI is just another API client)
    api_url: str = "http://127.0.0.1:8000"

    # --- RAG over the policy documents
    policies_dir: Path = Path("data/policies")
    chroma_dir: Path = Path("data/chroma")
    rag_top_k: int = Field(default=4, ge=1, le=20)
    # Chunks scoring below this cosine relevance are discarded before the LLM sees
    # them. None = a per-mode starting value (see rag.retriever); calibrate with evals.
    rag_min_relevance: float | None = Field(default=None, ge=0.0, le=1.0)

    # --- Optional LangSmith tracing. Traces contain prompts and answers: send only
    # synthetic data (or mask inputs/outputs) to a third-party service.
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "debit-recovery-agents"

    @model_validator(mode="after")
    def _require_langsmith_key(self) -> Self:
        if self.langsmith_tracing and self.langsmith_api_key is None:
            raise ValueError("LANGSMITH_TRACING=true requires LANGSMITH_API_KEY")
        return self

    @model_validator(mode="after")
    def _require_real_llm_config(self) -> Self:
        """Fail fast at startup instead of failing on the first LLM call."""
        if self.demo_mode:
            return self
        missing: list[str] = []
        if not self.llm_model:
            missing.append("LLM_MODEL")
        if not self.embeddings_model:
            missing.append("EMBEDDINGS_MODEL")
        if self.api_key is None:
            missing.append(_PROVIDER_KEY_ENV[self.llm_provider])
        if missing:
            raise ValueError(
                "DEMO_MODE=false requires these environment variables: "
                + ", ".join(missing)
                + ". Set them in .env (see .env.example) or set DEMO_MODE=true."
            )
        return self

    @property
    def api_key(self) -> SecretStr | None:
        """API key of the configured provider."""
        if self.llm_provider == "google_genai":
            return self.google_api_key
        return self.openai_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings (read once, then cached)."""
    return Settings()
