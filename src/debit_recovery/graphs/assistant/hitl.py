"""Human-in-the-loop nodes: an action runs only after a person approves its exact plan.

    action_agent --tool call--> prepare_action --ok--> human_review --approve--> action_tools
                                     |                      |
                                     +--policy violation--> END (explains why)
                                                            +--reject--> END

Why two nodes? When the graph resumes after ``interrupt()``, LangGraph runs the
interrupted node AGAIN FROM THE START (the resume value is returned by ``interrupt``
the second time). If planning and ``interrupt`` shared a node, the plan would be
recomputed on resume and could differ from what the reviewer saw. So:

- ``prepare_action`` plans once and stores the plan in the state (no interrupt);
- ``human_review`` only reads that stored plan and interrupts: nothing before the
  ``interrupt()`` call has side effects, so re-running it is harmless.

Every tool call of the AI message gets a ToolMessage answer on every path, because
chat APIs reject a conversation with an unanswered tool call.

Every decision is written to the append-only ``action_audit`` table: requested or
blocked here, approved or rejected after the interrupt, executed by the tool.
"""

from contextlib import closing
from typing import Any, Literal

from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langgraph.graph import END
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from debit_recovery.actions.audit import ASSISTANT_ACTOR, AuditEvent, AuditTrail, record_event
from debit_recovery.context import AppContext
from debit_recovery.db.connection import connect
from debit_recovery.graphs.assistant import prompts
from debit_recovery.graphs.assistant.action_review import (
    approval_request,
    blocked_reply,
    rejected_reply,
)
from debit_recovery.graphs.assistant.state import (
    Approval,
    AssistantState,
    PendingAction,
    ReviewDecision,
)
from debit_recovery.tools.action_tools import plan_for_call, thread_id_of


def _requested_calls(state: AssistantState) -> list[ToolCall]:
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or not last.tool_calls:
        raise RuntimeError("HITL nodes must run right after an AI message with tool calls")
    return last.tool_calls


def _stop(calls: list[ToolCall], tool_result: str, reply: str) -> Command[Any]:
    """End the turn without running any action: answer every call, then the user."""
    results = [
        ToolMessage(tool_result, tool_call_id=call["id"] or "", name=call["name"], status="error")
        for call in calls
    ]
    return Command(
        goto=END,
        update={
            "messages": [*results, AIMessage(reply)],
            "pending_action": None,
            "approval": None,
        },
    )


def _audit(
    runtime: Runtime[AppContext],
    pending: PendingAction,
    event: AuditEvent,
    actor: str,
    detail: dict[str, Any],
) -> None:
    trail = AuditTrail(thread_id_of(runtime.execution_info), pending["tool_call_id"])
    with closing(connect(runtime.context.db_path)) as conn:
        record_event(
            conn,
            trail,
            action=pending["plan"]["action"],
            member_id=pending["plan"]["member_id"],
            event=event,
            actor=actor,
            detail=detail,
        )


def prepare_action(
    state: AssistantState, runtime: Runtime[AppContext]
) -> Command[Literal["human_review", "__end__"]]:
    """Plan the requested action and check the policies before bothering a person."""
    calls = _requested_calls(state)
    if len(calls) != 1:
        return _stop(calls, "Refused: only one action per request.", prompts.ONE_ACTION_REPLY)
    call = calls[0]

    try:
        with closing(connect(runtime.context.db_path, read_only=True)) as conn:
            plan = plan_for_call(conn, call["name"], call["args"], runtime.context.as_of)
    except ValueError as error:
        return _stop(calls, f"Error: {error}", prompts.INVALID_ACTION_REPLY)

    pending: PendingAction = {
        "tool_call_id": call["id"] or "",
        "plan": plan.model_dump(mode="json"),
    }
    if plan.violations:
        # A person cannot approve what the policy forbids, so do not ask.
        _audit(runtime, pending, "blocked", ASSISTANT_ACTOR, {"violations": plan.violations})
        result = "Blocked by policy: " + "; ".join(plan.violations)
        return _stop(calls, result, blocked_reply(plan.violations))

    _audit(runtime, pending, "requested", ASSISTANT_ACTOR, {"plan": pending["plan"]})
    return Command(goto="human_review", update={"pending_action": pending})


def human_review(
    state: AssistantState, runtime: Runtime[AppContext]
) -> Command[Literal["action_tools", "__end__"]]:
    """Pause until a person approves or rejects the stored plan.

    Resume with ``graph.invoke(Command(resume={"decision": "approve", "reviewer": "ana",
    "role": "operator"}), config)``. An invalid answer is not an error: the node asks
    again, with the validation message, until it gets a valid one.
    """
    pending = state.get("pending_action")
    if pending is None:
        raise RuntimeError("human_review needs a pending_action")

    error: str | None = None
    while True:
        answer = interrupt(approval_request(pending, error))
        try:
            decision = ReviewDecision.model_validate(answer)
            break
        except ValidationError as exc:
            error = "Invalid response: " + "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'response'}: {e['msg']}" for e in exc.errors()
            )

    # From here on the code runs once: only after a valid answer arrived.
    calls = _requested_calls(state)
    actor = f"{decision.role}:{decision.reviewer}"
    if decision.decision == "reject":
        _audit(runtime, pending, "rejected", actor, {"reason": decision.reason})
        result = f"Rejected by reviewer {decision.reviewer}. Reason: {decision.reason or '-'}"
        return _stop(calls, result, rejected_reply(decision))
    if pending["plan"]["requires_supervisor"] and decision.role != "supervisor":
        _audit(runtime, pending, "rejected", actor, {"reason": "requires a supervisor"})
        return _stop(calls, "Rejected: requires a supervisor.", prompts.SUPERVISOR_REQUIRED_REPLY)

    _audit(runtime, pending, "approved", actor, {"reason": decision.reason})

    approval: Approval = {
        **pending,
        "reviewer": decision.reviewer,
        "role": decision.role,
        "reason": decision.reason,
    }
    return Command(goto="action_tools", update={"approval": approval, "pending_action": None})
