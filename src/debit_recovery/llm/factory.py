"""Single place where chat and embedding models are created.

The rest of the code receives a ``BaseChatModel`` / ``Embeddings`` and never knows
which provider is behind it (dependency injection): switching Gemini <-> OpenAI <->
demo is a change in ``.env``, not in code.
"""

import re

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

from debit_recovery.config import Settings
from debit_recovery.llm.demo import DemoChatModel
from debit_recovery.llm.demo_embeddings import DemoEmbeddings
from debit_recovery.llm.retrying_embeddings import RetryingEmbeddings
from debit_recovery.observability import ModelCallLogger

REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 2  # transient errors (429, 5xx) are retried with backoff by the SDK


def get_chat_model(settings: Settings) -> BaseChatModel:
    """Return the configured chat model (a deterministic fake in demo mode)."""
    if settings.demo_mode:
        return DemoChatModel(callbacks=[ModelCallLogger()])

    # Settings already validates this at startup; the check also narrows the types.
    if settings.llm_model is None or settings.api_key is None:
        raise ValueError("LLM_MODEL and the provider API key are required when DEMO_MODE=false")
    # One token bucket per model instance: every node of a graph shares it.
    # max_bucket_size=1: no bursts, requests are spaced evenly.
    rate_limiter = InMemoryRateLimiter(
        requests_per_second=settings.llm_requests_per_minute / 60, max_bucket_size=1
    )
    model = init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        api_key=settings.api_key.get_secret_value(),
        temperature=settings.llm_temperature,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
        rate_limiter=rate_limiter,
        callbacks=[ModelCallLogger()],
    )
    if not isinstance(model, BaseChatModel):  # a fixed model, not a configurable one
        raise TypeError(f"Unexpected model type: {type(model).__name__}")
    return model


def get_embeddings(settings: Settings) -> Embeddings:
    """Return the configured embedding model (word-hashing vectors in demo mode)."""
    if settings.demo_mode:
        return DemoEmbeddings()
    if settings.embeddings_model is None or settings.api_key is None:
        raise ValueError("EMBEDDINGS_MODEL and the provider API key are required")
    embeddings = init_embeddings(
        settings.embeddings_model,
        provider=settings.llm_provider,
        api_key=settings.api_key.get_secret_value(),
    )
    return RetryingEmbeddings(embeddings, attempts=MAX_RETRIES + 1)


def embeddings_signature(settings: Settings) -> str:
    """Identifier of the embedding space, e.g. 'demo' or 'google_genai-gemini-embedding-001'.

    Vectors from different models are not comparable, so each model gets its own
    Chroma collection; switching models can never mix vectors in one index.
    """
    if settings.demo_mode:
        return "demo"
    raw = f"{settings.llm_provider}-{settings.embeddings_model}"
    return re.sub(r"[^a-zA-Z0-9._-]", "-", raw)
