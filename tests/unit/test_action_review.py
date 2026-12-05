"""Tests for how actions are presented to the reviewer and to the user."""

from typing import Any

from debit_recovery.graphs.assistant.action_review import (
    approval_request,
    blocked_reply,
    describe_plan,
    rejected_reply,
)
from debit_recovery.graphs.assistant.state import PendingAction, ReviewDecision

RETRY: dict[str, Any] = {
    "action": "schedule_debit_retry",
    "member_id": "M0008",
    "debit_id": 47,
    "installment_number": 5,
    "amount_usd": "230.00",
    "retries_used": 1,
    "scheduled_for": "2026-12-07",
    "requires_supervisor": False,
    "violations": [],
}
AGREEMENT: dict[str, Any] = {
    "action": "create_payment_agreement",
    "member_id": "M0018",
    "failed_installments": 4,
    "total_usd": "1180.00",
    "installments": 4,
    "installment_usd": "295.00",
    "first_due_on": "2026-12-15",
    "requires_supervisor": True,
    "violations": [],
}


def test_describe_retry_plan() -> None:
    assert describe_plan(RETRY) == (
        "Reintentar el débito de la cuota 5 del socio M0008 por 230.00 USD el 2026-12-07 "
        "(reintento 2 de 2)."
    )


def test_describe_agreement_plan_mentions_the_supervisor() -> None:
    text = describe_plan(AGREEMENT)

    assert "4 cuotas mensuales de hasta 295.00 USD" in text
    assert text.endswith("Requiere aprobación de un supervisor.")


def test_approval_request_carries_plan_summary_and_error() -> None:
    pending: PendingAction = {"tool_call_id": "call-1", "plan": RETRY}

    request = approval_request(pending, error="Invalid response: decision: required")

    assert request["tool_call_id"] == "call-1"
    assert request["plan"] == RETRY
    assert request["summary"] == describe_plan(RETRY)
    assert request["requires_supervisor"] is False
    assert request["error"] == "Invalid response: decision: required"
    assert "error" not in approval_request(pending)


def test_blocked_reply_lists_every_violation() -> None:
    assert blocked_reply(["Uno.", "Dos."]) == (
        "No puedo proponer esa acción porque incumple las políticas:\n- Uno.\n- Dos."
    )


def test_rejected_reply_includes_the_reason_when_given() -> None:
    with_reason = ReviewDecision(decision="reject", reviewer="luis", reason="No aceptó")
    without = ReviewDecision(decision="reject", reviewer="luis")

    assert rejected_reply(with_reason).endswith("Motivo: No aceptó")
    assert rejected_reply(without) == "La acción fue rechazada por luis; no se ejecutó nada."
