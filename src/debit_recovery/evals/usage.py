"""Count model requests and tokens across everything run inside a ``with`` block,
including calls made deep inside graph nodes (no callbacks to pass around).

Same mechanism as ``langchain_core.callbacks.get_usage_metadata_callback``, but the
context variable is registered once at import, not once per call.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.tracers.context import register_configure_hook


class UsageCounter(UsageMetadataCallbackHandler):
    """Token usage per model (from the parent class) plus the number of requests."""

    def __init__(self) -> None:
        super().__init__()
        self._count_lock = threading.Lock()
        self.requests = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        with self._count_lock:
            self.requests += 1
        super().on_llm_end(response, **kwargs)


_current: ContextVar[UsageCounter | None] = ContextVar("debit_recovery_usage", default=None)
register_configure_hook(_current, inheritable=True)


@dataclass(frozen=True)
class Usage:
    requests: int
    input_tokens: int
    output_tokens: int

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.requests + other.requests,
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


def summarize(counter: UsageCounter) -> Usage:
    usage = counter.usage_metadata.values()
    return Usage(
        requests=counter.requests,
        input_tokens=sum(u.get("input_tokens", 0) for u in usage),
        output_tokens=sum(u.get("output_tokens", 0) for u in usage),
    )


@contextmanager
def track_usage() -> Iterator[UsageCounter]:
    counter = UsageCounter()
    token = _current.set(counter)
    try:
        yield counter
    finally:
        _current.reset(token)
