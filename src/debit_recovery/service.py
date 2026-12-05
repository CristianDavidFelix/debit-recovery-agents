"""Application service: what a client can do with the assistant, independent of the UI.

The CLI scripts use it now; the API (SSE) and the Streamlit UI will use it later, so
all of them follow the same rules:

- a conversation is a ``thread_id``; the checkpointer keeps its state between calls;
- while an action waits for approval, the thread accepts only a review, not new
  messages (otherwise the pending request would be silently abandoned);
- a review is validated (``ReviewDecision``) before it reaches the graph.
"""

import uuid
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from debit_recovery.actions.audit import requests_without_decision
from debit_recovery.context import AppContext
from debit_recovery.db.connection import connect
from debit_recovery.graphs.assistant.state import AssistantState, ReviewDecision

# Called with (node name, what the node returned) after every graph step.
StepCallback = Callable[[str, Any], None]
AssistantGraph = CompiledStateGraph[AssistantState, AppContext, AssistantState, AssistantState]


class PendingApprovalError(RuntimeError):
    """The thread has an action waiting for review; review it before asking more."""


class NoPendingApprovalError(RuntimeError):
    """A review was sent for a thread that is not waiting for one."""


@dataclass(frozen=True)
class TurnResult:
    thread_id: str
    answer: str | None  # None while an action waits for approval
    pending_approval: dict[str, Any] | None  # the approval request (see action_review.py)
    intent: str | None = None
    citations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PendingReview:
    thread_id: str
    requested_at: str
    request: dict[str, Any]


class AssistantService:
    def __init__(self, graph: AssistantGraph, context: AppContext) -> None:
        self._graph = graph
        self._context = context

    @staticmethod
    def new_thread_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def _config(thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}}

    def ask(self, thread_id: str, text: str, *, on_step: StepCallback | None = None) -> TurnResult:
        if self.pending_approval(thread_id) is not None:
            raise PendingApprovalError(f"Thread {thread_id} has an action waiting for review.")
        return self._run({"messages": [HumanMessage(text)]}, thread_id, on_step)

    def review(
        self, thread_id: str, decision: ReviewDecision, *, on_step: StepCallback | None = None
    ) -> TurnResult:
        if self.pending_approval(thread_id) is None:
            raise NoPendingApprovalError(f"Thread {thread_id} has no action waiting for review.")
        return self._run(Command(resume=decision.model_dump()), thread_id, on_step)

    def pending_approval(self, thread_id: str) -> dict[str, Any] | None:
        """The approval request a thread is paused on, if any."""
        state = self._graph.get_state(self._config(thread_id))
        if not state.interrupts:
            return None
        request: dict[str, Any] = state.interrupts[0].value
        return request

    def pending_reviews(self) -> list[PendingReview]:
        """Every action waiting for a reviewer, oldest first.

        The audit log says which requests have no decision yet; the checkpoint confirms
        the thread is still paused on that exact request.
        """
        with closing(connect(self._context.db_path, read_only=True)) as conn:
            requested = requests_without_decision(conn)
        pending = []
        for record in requested:
            request = self.pending_approval(record.thread_id)
            if request is not None and request["tool_call_id"] == record.tool_call_id:
                pending.append(PendingReview(record.thread_id, record.recorded_at, request))
        return pending

    def _run(self, value: Any, thread_id: str, on_step: StepCallback | None) -> TurnResult:
        config = self._config(thread_id)
        for step in self._graph.stream(value, config, context=self._context, stream_mode="updates"):
            if on_step is not None:
                for node, update in step.items():
                    on_step(node, update)
        return self._result(thread_id)

    def _result(self, thread_id: str) -> TurnResult:
        state = self._graph.get_state(self._config(thread_id))
        pending = self.pending_approval(thread_id)
        messages = state.values.get("messages", [])
        last = messages[-1] if messages else None
        answer = None
        if pending is None and isinstance(last, AIMessage) and not last.tool_calls:
            answer = last.text
        return TurnResult(
            thread_id=thread_id,
            answer=answer,
            pending_approval=pending,
            intent=state.values.get("intent"),
            citations=list(state.values.get("citations", [])),
        )
