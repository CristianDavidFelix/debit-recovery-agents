"""Application service: what a client can do with the assistant, independent of the UI.

The CLI scripts use it now; the API (SSE) and the Streamlit UI will use it later, so
all of them follow the same rules:

- a conversation is a ``thread_id``; the checkpointer keeps its state between calls;
- while an action waits for approval, the thread accepts only a review, not new
  messages (otherwise the pending request would be silently abandoned);
- a review is validated (``ReviewDecision``) before it reaches the graph.
"""

import uuid
from collections.abc import Callable, Iterator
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
class Step:
    """One graph step: the node that ran and what it returned (raw LangGraph update).

    Clients decide how to show it: the CLI prints details, the API sends a summary.
    ``node == "__interrupt__"`` means the graph paused for a human review.
    """

    node: str
    update: Any


# What a streamed turn yields: zero or more steps, then exactly one TurnResult.
TurnEvent = Step | TurnResult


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
        return _consume(self.ask_stream(thread_id, text), on_step)

    def ask_stream(self, thread_id: str, text: str) -> Iterator[TurnEvent]:
        """``ask`` step by step. The pending-approval check runs NOW, not on the first
        ``next()``: a web server must be able to refuse before it starts streaming."""
        if self.pending_approval(thread_id) is not None:
            raise PendingApprovalError(f"Thread {thread_id} has an action waiting for review.")
        return self._events({"messages": [HumanMessage(text)]}, thread_id)

    def review(
        self, thread_id: str, decision: ReviewDecision, *, on_step: StepCallback | None = None
    ) -> TurnResult:
        return _consume(self.review_stream(thread_id, decision), on_step)

    def review_stream(self, thread_id: str, decision: ReviewDecision) -> Iterator[TurnEvent]:
        """``review`` step by step; the check runs before returning, as in ``ask_stream``."""
        if self.pending_approval(thread_id) is None:
            raise NoPendingApprovalError(f"Thread {thread_id} has no action waiting for review.")
        return self._events(Command(resume=decision.model_dump()), thread_id)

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

    def _events(self, value: Any, thread_id: str) -> Iterator[TurnEvent]:
        config = self._config(thread_id)
        for step in self._graph.stream(value, config, context=self._context, stream_mode="updates"):
            for node, update in step.items():
                yield Step(node, update)
        yield self._result(thread_id)

    def _result(self, thread_id: str) -> TurnResult:
        state = self._graph.get_state(self._config(thread_id))
        pending = self.pending_approval(thread_id)
        messages = state.values.get("messages", [])
        last = messages[-1] if messages else None
        answer = None
        if pending is None and isinstance(last, AIMessage) and not last.tool_calls:
            answer = str(last.text)  # a plain str, not langchain's TextAccessor
        return TurnResult(
            thread_id=thread_id,
            answer=answer,
            pending_approval=pending,
            intent=state.values.get("intent"),
            citations=list(state.values.get("citations", [])),
        )


def _consume(events: Iterator[TurnEvent], on_step: StepCallback | None) -> TurnResult:
    """Run a streamed turn to the end, reporting each step; return its result."""
    for event in events:
        if isinstance(event, TurnResult):
            return event
        if on_step is not None:
            on_step(event.node, event.update)
    raise RuntimeError("the turn ended without a result")  # pragma: no cover
