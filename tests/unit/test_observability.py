"""Tests for model-call logging and the optional LangSmith setup (no network)."""

import logging
from typing import Any

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import SecretStr, ValidationError

from debit_recovery import observability
from debit_recovery.config import Settings
from debit_recovery.observability import ModelCallLogger, configure_logging, configure_tracing

FAKE_KEY = "test-not-a-real-key"  # pragma: allowlist secret


def _model(reply: AIMessage | Exception) -> GenericFakeChatModel:
    class _Failing(GenericFakeChatModel):
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            raise reply  # type: ignore[misc]

    if isinstance(reply, Exception):
        return _Failing(messages=iter([]), callbacks=[ModelCallLogger()])
    return GenericFakeChatModel(messages=iter([reply]), callbacks=[ModelCallLogger()])


def test_each_model_call_is_logged_with_node_latency_and_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reply = AIMessage(
        "Según la política del socio M0001...",
        usage_metadata={"input_tokens": 120, "output_tokens": 15, "total_tokens": 135},
    )
    with caplog.at_level(logging.INFO, logger="debit_recovery.llm.calls"):
        _model(reply).invoke("pregunta", config={"metadata": {"langgraph_node": "router"}})

    [record] = caplog.records
    message = record.getMessage()
    assert "node=router" in message
    assert "input_tokens=120 output_tokens=15" in message
    assert "latency_ms=" in message
    # Only metadata: neither the question nor the answer reaches the logs.
    assert "pregunta" not in message
    assert "M0001" not in message


def test_a_failed_model_call_is_logged_as_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with (
        caplog.at_level(logging.INFO, logger="debit_recovery.llm.calls"),
        pytest.raises(TimeoutError),
    ):
        _model(TimeoutError("slow")).invoke("hola")

    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert "error=TimeoutError" in record.getMessage()


def test_configure_logging_adds_one_handler_however_often_it_is_called() -> None:
    logger = logging.getLogger(observability.PACKAGE_LOGGER)
    before = list(logger.handlers)
    try:
        logger.handlers.clear()
        configure_logging("INFO")
        configure_logging("DEBUG")
        assert len(logger.handlers) == 1
        assert logger.level == logging.DEBUG
    finally:
        logger.handlers[:] = before


def test_tracing_is_off_by_default(clean_env: None) -> None:
    assert configure_tracing(Settings(_env_file=None)) is False


def test_tracing_on_configures_langsmith_in_code(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import langsmith

    calls: dict[str, Any] = {}
    monkeypatch.setattr(langsmith, "Client", lambda **kwargs: ("client", kwargs))
    monkeypatch.setattr(langsmith, "configure", lambda **kwargs: calls.update(kwargs))
    settings = Settings(
        _env_file=None,
        langsmith_tracing=True,
        langsmith_api_key=SecretStr(FAKE_KEY),
        langsmith_project="evals",
    )

    assert configure_tracing(settings) is True
    assert calls["enabled"] is True
    assert calls["project_name"] == "evals"
    assert calls["client"] == ("client", {"api_key": FAKE_KEY})


def test_tracing_without_a_key_fails_at_startup(clean_env: None) -> None:
    with pytest.raises(ValidationError, match="LANGSMITH_API_KEY"):
        Settings(_env_file=None, langsmith_tracing=True)
