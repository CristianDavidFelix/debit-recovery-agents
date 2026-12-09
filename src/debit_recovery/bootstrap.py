"""Composition root: the one place that turns settings into a ready-to-run graph.

Everything else receives its dependencies as parameters (model, retriever,
checkpointer). Entry points (the CLI scripts now; the API and the UI later) call
these functions, so they all assemble the assistant the same way.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph

from debit_recovery.config import Settings
from debit_recovery.context import AppContext
from debit_recovery.db.seed import seed_database
from debit_recovery.graphs.assistant import build_assistant_graph
from debit_recovery.graphs.assistant.state import AssistantState
from debit_recovery.llm import embeddings_signature, get_chat_model, get_embeddings
from debit_recovery.postcall.graph import build_postcall_graph
from debit_recovery.postcall.processor import PostCallProcessor
from debit_recovery.rag import PolicyRetriever, build_policy_index, policy_index_exists
from debit_recovery.service import AssistantService


def prepare_data(settings: Settings) -> list[str]:
    """Create what a fresh install lacks: the synthetic database and the policy index.

    Existing data is never touched, so it is safe on every start (the Docker image
    runs it before the API). Returns what was done, for the log.
    """
    done: list[str] = []
    if not settings.database_path.exists():
        settings.database_path.parent.mkdir(parents=True, exist_ok=True)
        seed_database(settings.database_path)
        done.append(f"seeded {settings.database_path}")
    signature = embeddings_signature(settings)
    if not policy_index_exists(settings.chroma_dir, signature):
        chunks = build_policy_index(
            settings.policies_dir, settings.chroma_dir, get_embeddings(settings), signature
        )
        done.append(f"indexed {chunks} policy chunks ({signature})")
    return done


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


@contextmanager
def open_assistant_service(settings: Settings) -> Iterator[AssistantService]:
    """The assistant with persistent conversations, ready for a CLI, API or UI.

    Checkpoints go to ``settings.checkpoint_db_path`` (SQLite), so a conversation, and
    an action waiting for approval, survive a restart. ``check_same_thread=False``
    lets a web server use the connection from worker threads; ``SqliteSaver``
    serializes access with its own lock.
    """
    settings.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.checkpoint_db_path, check_same_thread=False)
    try:
        graph = build_assistant(settings, checkpointer=SqliteSaver(conn))
        yield AssistantService(graph, AppContext.from_settings(settings))
    finally:
        conn.close()


def build_postcall_processor(settings: Settings) -> PostCallProcessor:
    """The post-call pipeline with the configured model (no checkpointer needed)."""
    graph = build_postcall_graph(get_chat_model(settings))
    return PostCallProcessor(graph, AppContext.from_settings(settings))
