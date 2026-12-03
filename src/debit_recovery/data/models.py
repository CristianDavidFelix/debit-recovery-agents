"""Typed results returned by the query layer.

Money: the database stores integer cents; here it becomes ``Decimal`` dollars
(never ``float``), serialized to JSON as a string like ``"120.00"``.

Data minimization: these models deliberately leave out the national ID and the
phone number, and expose only the last 4 digits of the account. An agent cannot
leak what its tools never return.
"""

from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

MemberStatusValue = Literal["active", "delinquent", "closed"]
FailureReason = Literal["insufficient_funds", "account_closed", "invalid_account_data"]
CallOutcomeValue = Literal[
    "promise_to_pay", "refused", "wrong_number", "requested_human", "dropped", "no_answer"
]

_CENT = Decimal("0.01")


def cents_to_usd(cents: int) -> Decimal:
    """1234 -> Decimal('12.34')."""
    return (Decimal(cents) / 100).quantize(_CENT)


class MemberStatus(BaseModel):
    member_id: str
    full_name: str
    cooperative: str
    status: MemberStatusValue
    account_last4: str
    monthly_installment_usd: Decimal
    failed_debits_total: int
    failed_amount_total_usd: Decimal
    has_active_agreement: bool


class FailedDebit(BaseModel):
    debit_id: int
    installment_number: int
    scheduled_on: date
    amount_usd: Decimal
    failure_reason: FailureReason


class FailedDebitsReport(BaseModel):
    member_id: str
    window_start: date
    window_end: date
    failed_debits: list[FailedDebit]
    total_failed_usd: Decimal


class CallOutcome(BaseModel):
    call_id: int
    started_at: datetime
    duration_seconds: int
    outcome: CallOutcomeValue
    promised_amount_usd: Decimal | None
    promised_on: date | None
    summary: str | None
