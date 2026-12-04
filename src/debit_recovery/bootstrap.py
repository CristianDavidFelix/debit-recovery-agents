"""Composition root: the one place that turns settings into a ready-to-run graph.

Everything else receives its dependencies as parameters (model, retriever,
checkpointer). Entry points (the CLI script now; the API and the UI later) call
these functions, so they all assemble the assistant the same way.
"""

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from debit_recovery.config import Settings
from debit_recovery.context import AppContext
from debit_recovery.graphs.assistant import build_assistant_graph
from debit_recovery.graphs.assistant.state import AssistantState
from debit_recovery.llm import embeddings_signature, get_chat_model, get_embeddings
from debit_recovery.rag import PolicyRetriever


def open_policy_retriever(settings: Settings) -> PolicyRetriever:
    """Open the policy index built for the configured embedding model.

    Raises ``PolicyIndexMissingError`` if ``scripts/ingest_policies.py`` has not run.
    """
    return PolicyRetriever.open(
        settings.chroma_dir,
        get_embeddings(settings),
        embeddings_signature(settings),
        top_k=settings.rag_top_k,
        min_relevance=settings.rag_min_relevance,
    )


def build_assistant(
    settings: Settings, *, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[AssistantState, AppContext, AssistantState, AssistantState]:
    return build_assistant_graph(
        get_chat_model(settings), open_policy_retriever(settings), checkpointer=checkpointer
    )
