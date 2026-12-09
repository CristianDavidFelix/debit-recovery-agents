"""Retry transient failures of an embedding model.

Chat models take ``max_retries`` in ``init_chat_model``; the provider wrappers for
embeddings do not all offer it (langchain-google-genai 4.5 does not pass retry options
to its client). One Google ``500 INTERNAL`` while embedding a question would otherwise
fail the whole turn. This wrapper works the same for any provider.
"""

import logging
import time
from collections.abc import Callable

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class RetryingEmbeddings(Embeddings):
    def __init__(
        self,
        inner: Embeddings,
        *,
        attempts: int = 3,
        base_delay_seconds: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.inner = inner
        self._attempts = attempts
        self._base_delay = base_delay_seconds
        self._sleep = sleep

    def _with_retries[T](self, call: Callable[[], T]) -> T:
        for attempt in range(1, self._attempts + 1):
            try:
                return call()
            except Exception as error:
                if attempt == self._attempts:
                    raise
                delay = self._base_delay * 2 ** (attempt - 1)
                logger.warning(
                    "Embedding attempt %d/%d failed (%s); retrying in %.0f s",
                    attempt, self._attempts, type(error).__name__, delay,
                )  # fmt: skip
                self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._with_retries(lambda: self.inner.embed_documents(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._with_retries(lambda: self.inner.embed_query(text))
