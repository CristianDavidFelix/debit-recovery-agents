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
"exactly once" come from the database instead: ``external_call_id`` is UNIQUE, so a
webhook delivered twice is detected (before spending tokens) or ignored on insert.
"""

import json
from contextlib import closing
from datetime import UTC, datetime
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
from debit_recovery.postcall import prompts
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


def _is_duplicate(runtime: Runtime[AppContext], external_call_id: str) -> bool:
    with closing(connect(runtime.context.db_path, read_only=True)) as conn:
        row = conn.execute(
            "SELECT 1 FROM calls WHERE external_call_id = ?", (external_call_id,)
        ).fetchone()
    return row is not None


def prepare(state: PostCallState, runtime: Runtime[AppContext]) -> dict[str, Any]:
    """Skip duplicates, reject unusable input, and mask personal data for the LLM."""
    call = state["call"]
    if _is_duplicate(runtime, call.external_call_id):
        return {"status": "duplicate"}

    issues = []
    with closing(connect(runtime.context.db_path, read_only=True)) as conn:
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
    call, analysis = state["call"], state["analysis"]
    if analysis is None:  # pragma: no cover - only reached after a valid analysis
        raise RuntimeError("save needs an analysis")
    amount = analysis.promised_amount_usd
    with closing(connect(runtime.context.db_path)) as conn, conn:
        # The debit this call was about: the member's latest failure before the call.
        debit = conn.execute(
            """
            SELECT debit_id FROM debits
             WHERE member_id = ? AND status = 'failed' AND scheduled_on <= ?
             ORDER BY scheduled_on DESC LIMIT 1
            """,
            (call.member_id, call.started_at.date().isoformat()),
        ).fetchone()
        cursor = conn.execute(
            """
            INSERT INTO calls (external_call_id, member_id, debit_id, started_at,
                               duration_seconds, outcome, promised_amount_cents,
                               promised_on, summary, needs_human_followup)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (external_call_id) DO NOTHING
            """,
            (
                call.external_call_id,
                call.member_id,
                debit["debit_id"] if debit else None,
                call.started_at.isoformat(timespec="minutes"),
                call.duration_seconds,
                analysis.outcome,
                int(amount * 100) if amount is not None else None,
                analysis.promised_on.isoformat() if analysis.promised_on else None,
                analysis.summary.strip(),
                int(analysis.needs_human_followup),
            ),
        )
    if cursor.rowcount == 0:  # a concurrent run saved it first
        return {"status": "duplicate"}
    return {"status": "saved", "call_id": cursor.lastrowid}


def queue_for_review(state: PostCallState, runtime: Runtime[AppContext]) -> dict[str, Any]:
    call, analysis = state["call"], state.get("analysis")
    with closing(connect(runtime.context.db_path)) as conn, conn:
        conn.execute(
            """
            INSERT INTO postcall_review_queue (external_call_id, member_id, queued_at,
                                               reason, issues, analysis)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                call.external_call_id,
                call.member_id,
                datetime.now(UTC).isoformat(timespec="seconds"),
                "invalid_input" if analysis is None else "validation_failed",
                json.dumps(state["issues"], ensure_ascii=False),
                analysis.model_dump_json() if analysis else None,
            ),
        )
    return {"status": "queued_for_review"}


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
