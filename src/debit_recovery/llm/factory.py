"""Single place where chat models are created.

The rest of the code receives a ``BaseChatModel`` and never knows which provider
is behind it (dependency injection): switching Gemini <-> OpenAI <-> demo is a
change in ``.env``, not in code.
"""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from debit_recovery.config import Settings
from debit_recovery.llm.demo import DemoChatModel

REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 2  # transient errors (429, 5xx) are retried with backoff by the SDK


def get_chat_model(settings: Settings) -> BaseChatModel:
    """Return the configured chat model (a deterministic fake in demo mode)."""
    if settings.demo_mode:
        return DemoChatModel()

    # Settings already validates this at startup; the check also narrows the types.
    if settings.llm_model is None or settings.api_key is None:
        raise ValueError("LLM_MODEL and the provider API key are required when DEMO_MODE=false")
    model = init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        api_key=settings.api_key.get_secret_value(),
        temperature=settings.llm_temperature,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )
    if not isinstance(model, BaseChatModel):  # a fixed model, not a configurable one
        raise TypeError(f"Unexpected model type: {type(model).__name__}")
    return model
