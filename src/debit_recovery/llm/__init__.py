"""Model creation: real providers (``init_chat_model``/``init_embeddings``) or demo models."""

from debit_recovery.llm.demo import DemoChatModel
from debit_recovery.llm.demo_embeddings import DemoEmbeddings
from debit_recovery.llm.factory import embeddings_signature, get_chat_model, get_embeddings
from debit_recovery.llm.retrying_embeddings import RetryingEmbeddings

__all__ = [
    "DemoChatModel",
    "DemoEmbeddings",
    "RetryingEmbeddings",
    "embeddings_signature",
    "get_chat_model",
    "get_embeddings",
]
