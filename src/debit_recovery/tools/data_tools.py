"""LangChain tools the data agent can call.

Each tool is a thin wrapper around a function in ``debit_recovery.data.queries``:
1. Pydantic validates the arguments the LLM produced (format, ranges). Bad input
   becomes an error message for the model instead of reaching SQL.
2. The database path and "today" come from ``ToolRuntime`` (``AppContext``), which
   is hidden from the model.
3. The connection is read-only: these tools cannot modify data.
4. The result is JSON, so the model reads exact figures instead of prose.

The docstring of each tool is the description the LLM sees: it is part of the prompt.
"""

from contextlib import closing
from typing import Any

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, field_validator

from debit_recovery.context import AppContext
from debit_recovery.data import queries
from debit_recovery.db.connection import connect

MEMBER_ID_PATTERN = r"^M\d{4}$"


class MemberIdInput(BaseModel):
    member_id: str = Field(
        pattern=MEMBER_ID_PATTERN,
        description="Member ID: the letter M followed by 4 digits, e.g. M0042.",
    )

    @field_validator("member_id", mode="before")
    @classmethod
    def _normalize(cls, value: Any) -> Any:
        """Accept ' m0042 ' from the model; the pattern is checked afterwards."""
        return value.strip().upper() if isinstance(value, str) else value


class FailedDebitsInput(MemberIdInput):
    months: int = Field(
        default=3,
        ge=1,
        le=12,
        description="How many calendar months back to look, including the current one (1-12).",
    )


def _not_found(member_id: str) -> str:
    return f"No member found with ID {member_id}."


@tool("get_member_status", args_schema=MemberIdInput)
def get_member_status(member_id: str, runtime: ToolRuntime[AppContext]) -> str:
    """Get a member's profile and debt summary: cooperative, account status
    (active/delinquent/closed), monthly installment, number and total amount of
    failed debits, and whether they have an active payment agreement."""
    with closing(connect(runtime.context.db_path, read_only=True)) as conn:
        status = queries.get_member_status(conn, member_id)
    return status.model_dump_json() if status else _not_found(member_id)


@tool("get_failed_debits", args_schema=FailedDebitsInput)
def get_failed_debits(member_id: str, months: int, runtime: ToolRuntime[AppContext]) -> str:
    """List a member's failed automatic debits in the last N calendar months,
    with date, amount and failure reason (insufficient_funds, account_closed,
    invalid_account_data), plus the total failed amount."""
    with closing(connect(runtime.context.db_path, read_only=True)) as conn:
        if not queries.member_exists(conn, member_id):
            return _not_found(member_id)
        report = queries.get_failed_debits(conn, member_id, months, runtime.context.as_of)
    return report.model_dump_json()


@tool("get_last_call_outcome", args_schema=MemberIdInput)
def get_last_call_outcome(member_id: str, runtime: ToolRuntime[AppContext]) -> str:
    """Get the most recent collection call to a member: when it happened, its
    outcome (promise_to_pay, refused, wrong_number, requested_human, dropped,
    no_answer) and, if there was a promise, the promised amount and date."""
    with closing(connect(runtime.context.db_path, read_only=True)) as conn:
        if not queries.member_exists(conn, member_id):
            return _not_found(member_id)
        call = queries.get_last_call_outcome(conn, member_id)
    return call.model_dump_json() if call else f"Member {member_id} has no recorded calls."


DATA_TOOLS: list[BaseTool] = [get_member_status, get_failed_debits, get_last_call_outcome]
