"""Model creation: real providers (``init_chat_model``/``init_embeddings``) or demo models."""

from debit_recovery.llm.demo import DemoChatModel
from debit_recovery.llm.demo_embeddings import DemoEmbeddings
from debit_recovery.llm.factory import embeddings_signature, get_chat_model, get_embeddings

__all__ = [
    "DemoChatModel",
    "DemoEmbeddings",
    "embeddings_signature",
    "get_chat_model",
    "get_embeddings",
]
