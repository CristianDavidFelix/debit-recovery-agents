"""Chat model creation: real providers via ``init_chat_model`` or the offline demo model."""

from debit_recovery.llm.demo import DemoChatModel
from debit_recovery.llm.factory import get_chat_model

__all__ = ["DemoChatModel", "get_chat_model"]
