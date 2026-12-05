"""LangChain tools the action agent can request. They WRITE, so they never run unreviewed.

How a call flows (see graphs/assistant/graph.py):
1. the model requests e.g. ``schedule_debit_retry(member_id="M0008")``;
2. ``review_action`` builds the plan with ``plan_for_call`` (read-only), and asks a
   person to approve it with ``interrupt()``;
3. on approval it stores the approved plan in the state under ``approval``;
4. only then does the ToolNode run the tool, which executes THAT plan.

Defence in depth: even if a bug wired the tool node without the review, the tool
refuses to write without an approval for its own ``tool_call_id``.
"""

import json
import sqlite3
from contextlib import closing
from datetime import date
from typing import Any

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool
from langgraph.runtime import ExecutionInfo
from pydantic import Field, ValidationError

from debit_recovery.actions import (
    ActionBlockedError,
    ActionPlan,
    AgreementPlan,
    AuditTrail,
    RetryPlan,
    execute_plan,
    plan_debit_retry,
    plan_payment_agreement,
)
from debit_recovery.context import AppContext
from debit_recovery.db.connection import connect
from debit_recovery.tools.data_tools import MemberIdInput


class AgreementInput(MemberIdInput):
    installments: int = Field(
        default=3,
        description="Number of monthly installments requested (policy: 2-6, up to 12 "
        "for debts above USD 1,500 with supervisor approval).",
    )


def thread_id_of(execution_info: ExecutionInfo | None) -> str:
    """The conversation a node or tool runs in (graphs without a checkpointer have none)."""
    thread_id = execution_info.thread_id if execution_info else None
    return str(thread_id) if thread_id else "no-thread"


def _approved_plan(runtime: ToolRuntime[AppContext, Any]) -> tuple[ActionPlan, str] | str:
    """The plan approved for THIS tool call and who approved it, or a refusal message."""
    approval = runtime.state.get("approval")
    if not approval or approval.get("tool_call_id") != runtime.tool_call_id:
        return "Refused: this action has not been approved by a reviewer."
    plan_data = approval["plan"]
    plan_model = RetryPlan if plan_data["action"] == "schedule_debit_retry" else AgreementPlan
    plan = plan_model.model_validate(plan_data)
    if plan.requires_supervisor and approval["role"] != "supervisor":
        return "Refused: this action requires a supervisor's approval."
    return plan, f"{approval['role']}:{approval['reviewer']}"


def _execute(runtime: ToolRuntime[AppContext, Any], result_key: str) -> str:
    approved = _approved_plan(runtime)
    if isinstance(approved, str):
        return approved
    plan, approved_by = approved
    with closing(connect(runtime.context.db_path)) as conn:
        try:
            row_id = execute_plan(
                conn,
                plan,
                as_of=runtime.context.as_of,
                approved_by=approved_by,
                trail=AuditTrail(thread_id_of(runtime.execution_info), runtime.tool_call_id or ""),
            )
        except ActionBlockedError as error:
            return f"Blocked: {'; '.join(error.reasons)}"
    result = plan.model_dump(mode="json", exclude={"violations"})
    result.update({result_key: row_id, "approved_by": approved_by})
    return json.dumps(result, ensure_ascii=False)


@tool("schedule_debit_retry", args_schema=MemberIdInput)
def schedule_debit_retry(member_id: str, runtime: ToolRuntime[AppContext, Any]) -> str:
    """Schedule a new attempt of a member's most recent failed debit that the policy
    allows to retry. The date is chosen by the policy rules. Requires human approval."""
    return _execute(runtime, "retry_id")


@tool("create_payment_agreement", args_schema=AgreementInput)
def create_payment_agreement(
    member_id: str, installments: int, runtime: ToolRuntime[AppContext, Any]
) -> str:
    """Create a payment agreement that spreads all of a member's failed installments
    over N monthly payments. Requires human approval."""
    return _execute(runtime, "agreement_id")


ACTION_TOOLS: list[BaseTool] = [schedule_debit_retry, create_payment_agreement]


def plan_for_call(
    conn: sqlite3.Connection, tool_name: str, args: dict[str, Any], as_of: date
) -> ActionPlan:
    """The plan an action tool call WOULD execute (read-only). Raises ``ValueError``
    for an unknown tool or invalid arguments (the same validation the tool applies)."""
    try:
        if tool_name == "schedule_debit_retry":
            retry = MemberIdInput.model_validate(args)
            return plan_debit_retry(conn, retry.member_id, as_of)
        if tool_name == "create_payment_agreement":
            agreement = AgreementInput.model_validate(args)
            return plan_payment_agreement(conn, agreement.member_id, agreement.installments, as_of)
    except ValidationError as error:
        raise ValueError(f"Invalid arguments for {tool_name}: {error}") from error
    raise ValueError(f"Unknown action tool: {tool_name}")
