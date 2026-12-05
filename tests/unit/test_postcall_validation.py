"""Tests for the deterministic checks of a call analysis."""

from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pytest

from debit_recovery.postcall.models import CallAnalysis, CallRecord, TranscriptTurn
from debit_recovery.postcall.validation import amounts_said_by_member, validate_analysis

CALL = CallRecord(
    external_call_id="call-x",
    member_id="M0008",
    started_at=datetime(2026, 11, 25, 10, 0),
    duration_seconds=120,
    transcript=[
        TranscriptTurn(role="agent", text="Su débito de 230 dólares falló."),
        TranscriptTurn(role="user", text="No me alcanza, pero puedo pagar 115,50 dólares."),
    ],
)
VALID_PROMISE: dict[str, Any] = {
    "summary": "El socio se comprometió a pagar una parte de la cuota.",
    "outcome": "promise_to_pay",
    "promised_amount_usd": Decimal("115.50"),
    "promised_on": date(2026, 12, 1),
    "escalation_reason": "none",
    "needs_human_followup": False,
}


def analysis(**changes: Any) -> CallAnalysis:
    return CallAnalysis(**{**VALID_PROMISE, **changes})


def test_member_amounts_ignore_what_the_agent_said() -> None:
    assert amounts_said_by_member(CALL) == {Decimal("115.50")}


def test_valid_analysis_has_no_issues() -> None:
    assert validate_analysis(analysis(), CALL) == []


@pytest.mark.parametrize(
    ("changes", "expected_issue"),
    [
        ({"promised_amount_usd": None}, "promised_amount_usd is missing"),
        ({"promised_amount_usd": Decimal("230")}, "not an amount the member said"),
        ({"promised_on": None}, "promised_on is missing"),
        ({"promised_on": date(2026, 11, 20)}, "before the call date"),
        ({"promised_on": date(2027, 12, 1)}, "more than 60 days"),
        ({"outcome": "refused"}, "only promise_to_pay may have"),
        (
            {"outcome": "requested_human", "promised_amount_usd": None, "promised_on": None},
            "requires escalation_reason requested_human",
        ),
        ({"escalation_reason": "vulnerability"}, "needs_human_followup must be true"),
        ({"needs_human_followup": True}, "needs_human_followup must be true"),
        ({"summary": "  "}, "summary is empty"),
        ({"summary": "x" * 601}, "longer than 600"),
        ({"summary": "Pidió que lo llamen al 0991234567."}, "personal data"),
    ],
)
def test_each_rule(changes: dict[str, Any], expected_issue: str) -> None:
    issues = validate_analysis(analysis(**changes), CALL)

    assert any(expected_issue in issue for issue in issues), issues
