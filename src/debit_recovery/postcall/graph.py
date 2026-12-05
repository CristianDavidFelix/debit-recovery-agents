"""The post-call pipeline as a LangGraph graph.

    START -> prepare --duplicate--> END
                     --invalid input--> queue_for_review -> END
                     --ok--> extract -> validate --valid--> save -> END
                                ^           |
                                +--retry----+  (with the issues as feedback, max 2 attempts)
                                            +--still invalid--> queue_for_review -> END

A workflow, not an agent: the steps are fixed and only ``extract`` calls the LLM.
LangGraph still pays off: the retry loop is an explicit edge, every step is visible
in traces, and the same graph serves the batch CLI and the webhook.

No checkpointer: each call is processed independently in one run. Durability and
"exactly once" come from the database instead: ``external_call_id`` is UNIQUE in
``calls`` (and unique among PENDING reviews), so a webhook delivered twice is detected
before spending tokens, or ignored on insert if two runs race.
"""

from contextlib import closing
from typing import Any, Literal, NotRequired, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from debit_recovery.context import AppContext
from debit_recovery.data import queries
from debit_recovery.db.connection import connect
from debit_recovery.guardrails import mask_pii
from debit_recovery.postcall import prompts, repository
from debit_recovery.postcall.models import CallAnalysis, CallRecord
from debit_recovery.postcall.validation import validate_analysis

MAX_EXTRACTION_ATTEMPTS = 2

PostCallStatus = Literal["saved", "duplicate", "queued_for_review"]


class PostCallState(TypedDict):
    call: CallRecord
    masked_transcript: NotRequired[str]
    analysis: NotRequired[CallAnalysis | None]
    issues: NotRequired[list[str]]
    attempts: NotRequired[int]
    status: NotRequired[PostCallStatus]
    call_id: NotRequired[int | None]  # row in `calls` when saved
    review_id: NotRequired[int | None]  # row in `postcall_review_queue` when queued


def prepare(state: PostCallState, runtime: Runtime[AppContext]) -> dict[str, Any]:
    """Skip duplicates, reject unusable input, and mask personal data for the LLM."""
    call = state["call"]
    issues = []
    with closing(connect(runtime.context.db_path, read_only=True)) as conn:
        if repository.already_received(conn, call.external_call_id):
            return {"status": "duplicate"}  # before spending any tokens
        if not queries.member_exists(conn, call.member_id):
            issues.append(f"unknown member_id {call.member_id}.")
    if not call.transcript:
        issues.append("empty transcript.")
    # Data minimization: the model never sees phone, ID, account numbers or emails.
    return {"masked_transcript": mask_pii(call.transcript_text()), "issues": issues, "attempts": 0}


def after_prepare(state: PostCallState) -> str:
    if state.get("status") == "duplicate":
        return END
    return "queue_for_review" if state["issues"] else "extract"


class Extractor:
    """The only LLM step. Built once per graph from the injected model."""

    def __init__(self, llm: BaseChatModel) -> None:
        self._llm = llm.with_structured_output(CallAnalysis)

    def __call__(self, state: PostCallState) -> dict[str, Any]:
        call = state["call"]
        messages: list[BaseMessage] = [
            SystemMessage(prompts.EXTRACTION_PROMPT.format(call_date=call.started_at.date())),
            HumanMessage(state["masked_transcript"]),
        ]
        previous = state.get("analysis")
        if previous is not None and state["issues"]:
            messages.append(
                HumanMessage(
                    prompts.RETRY_FEEDBACK.format(
                        issues="\n".join(f"- {issue}" for issue in state["issues"]),
                        previous=previous.model_dump_json(),
                    )
                )
            )
        analysis = self._llm.invoke(messages)
        if not isinstance(analysis, CallAnalysis):
            raise TypeError(f"Extraction returned {type(analysis).__name__}, not CallAnalysis")
        return {"analysis": analysis, "attempts": state["attempts"] + 1}


def validate(state: PostCallState) -> dict[str, Any]:
    analysis = state["analysis"]
    if analysis is None:  # pragma: no cover - extract always sets it
        raise RuntimeError("validate needs an analysis")
    return {"issues": validate_analysis(analysis, state["call"])}


def after_validate(state: PostCallState) -> str:
    if not state["issues"]:
        return "save"
    if state["attempts"] < MAX_EXTRACTION_ATTEMPTS:
        return "extract"
    return "queue_for_review"


def save(state: PostCallState, runtime: Runtime[AppContext]) -> dict[str, Any]:
    analysis = state["analysis"]
    if analysis is None:  # pragma: no cover - only reached after a valid analysis
        raise RuntimeError("save needs an analysis")
    with closing(connect(runtime.context.db_path)) as conn, conn:
        call_id = repository.insert_call(conn, state["call"], analysis)
    if call_id is None:  # a concurrent run saved it first
        return {"status": "duplicate"}
    return {"status": "saved", "call_id": call_id}


def queue_for_review(state: PostCallState, runtime: Runtime[AppContext]) -> dict[str, Any]:
    analysis = state.get("analysis")
    with closing(connect(runtime.context.db_path)) as conn, conn:
        review_id = repository.enqueue(
            conn,
            state["call"],
            reason="invalid_input" if analysis is None else "validation_failed",
            issues=state["issues"],
            analysis=analysis,
        )
    if review_id is None:  # a concurrent run queued it first
        return {"status": "duplicate"}
    return {"status": "queued_for_review", "review_id": review_id}


def build_postcall_graph(
    llm: BaseChatModel,
) -> CompiledStateGraph[PostCallState, AppContext, PostCallState, PostCallState]:
    builder = StateGraph(PostCallState, context_schema=AppContext)
    builder.add_node("prepare", prepare)
    builder.add_node("extract", Extractor(llm))
    builder.add_node("validate", validate)
    builder.add_node("save", save)
    builder.add_node("queue_for_review", queue_for_review)

    builder.add_edge(START, "prepare")
    builder.add_conditional_edges("prepare", after_prepare, ["extract", "queue_for_review", END])
    builder.add_edge("extract", "validate")
    builder.add_conditional_edges(
        "validate", after_validate, ["save", "extract", "queue_for_review"]
    )
    builder.add_edge("save", END)
    builder.add_edge("queue_for_review", END)
    return builder.compile()
