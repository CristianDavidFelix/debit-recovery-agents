"""Tests for ``debit_recovery.config``.

``_env_file=None`` makes every test ignore a developer's local ``.env``,
so results depend only on what each test sets.
"""

import pytest
from pydantic import ValidationError

from debit_recovery.config import Settings

ENV_VARS = (
    "DEMO_MODE",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "EMBEDDINGS_MODEL",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_run_in_demo_mode_without_keys() -> None:
    settings = Settings(_env_file=None)

    assert settings.demo_mode is True
    assert settings.llm_provider == "google_genai"
    assert settings.api_key is None


def test_real_mode_without_config_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)

    message = str(exc_info.value)
    assert "LLM_MODEL" in message
    assert "EMBEDDINGS_MODEL" in message
    assert "GOOGLE_API_KEY" in message


def test_real_mode_with_full_config_is_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("EMBEDDINGS_MODEL", "some-embeddings")
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")

    settings = Settings(_env_file=None)

    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "test-not-a-real-key"


def test_api_key_is_masked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-not-a-real-key")

    settings = Settings(_env_file=None)

    assert "test-not-a-real-key" not in repr(settings)
