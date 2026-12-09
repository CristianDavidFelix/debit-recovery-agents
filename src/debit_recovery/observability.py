"""Logging and tracing setup, applied once at startup by the API and the scripts.

- Every chat-model call is logged with its graph node, model, latency and tokens.
  Never the prompt or the answer: they can contain personal data.
- LangSmith tracing (optional) is configured in code from Settings, so the key can
  live in ``.env`` like the others: pydantic-settings does not export ``.env`` to the
  process environment, which is where LangSmith would otherwise look for it.
"""

import logging
import threading
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from debit_recovery.config import Settings

PACKAGE_LOGGER = "debit_recovery"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
call_logger = logging.getLogger(f"{PACKAGE_LOGGER}.llm.calls")


class ModelCallLogger(BaseCallbackHandler):
    """Log one line per chat-model call.

    The latency runs from the start callback to the end callback, so it includes the
    wait for the client-side rate limiter (the latency the user actually sees).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started: dict[UUID, tuple[float, str, str]] = {}

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        metadata = metadata or {}
        node = str(metadata.get("langgraph_node", "-"))
        model = str(metadata.get("ls_model_name", "-"))
        with self._lock:
            self._started[run_id] = (time.perf_counter(), node, model)

    def _finish(self, run_id: UUID) -> tuple[int, str, str]:
        with self._lock:
            started, node, model = self._started.pop(run_id, (time.perf_counter(), "-", "-"))
        return round((time.perf_counter() - started) * 1000), node, model

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        latency_ms, node, model = self._finish(run_id)
        usage: dict[str, Any] = {}
        generation = response.generations[0][0] if response.generations else None
        if isinstance(generation, ChatGeneration) and isinstance(generation.message, AIMessage):
            usage = dict(generation.message.usage_metadata or {})
        call_logger.info(
            "model call node=%s model=%s latency_ms=%d input_tokens=%s output_tokens=%s",
            node, model, latency_ms,
            usage.get("input_tokens", "-"), usage.get("output_tokens", "-"),
        )  # fmt: skip

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        latency_ms, node, model = self._finish(run_id)
        call_logger.warning(
            "model call failed node=%s model=%s latency_ms=%d error=%s",
            node, model, latency_ms, type(error).__name__,
        )  # fmt: skip


def configure_logging(level: str) -> None:
    """Send the project's logs to stderr at ``level``.

    Only the project's logger is configured, so this works under uvicorn (which sets
    up its own loggers) and does not change how third-party libraries log.
    """
    logger = logging.getLogger(PACKAGE_LOGGER)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)


def configure_tracing(settings: Settings) -> bool:
    """Turn on LangSmith tracing when configured. Returns whether it is on."""
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        return False
    import langsmith

    langsmith.configure(
        client=langsmith.Client(api_key=settings.langsmith_api_key.get_secret_value()),
        enabled=True,
        project_name=settings.langsmith_project,
    )
    logging.getLogger(PACKAGE_LOGGER).info(
        "LangSmith tracing on (project: %s)", settings.langsmith_project
    )
    return True


def configure_observability(settings: Settings) -> None:
    configure_logging(settings.log_level)
    configure_tracing(settings)
