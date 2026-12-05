"""Pure helpers for the human review of actions: describe a plan, build the request.

The approval request is plain JSON (``interrupt`` stores it in the checkpoint and the
API sends it to the reviewer's screen), so it carries the plan as data plus a Spanish
summary a person can read in five seconds.
"""

from typing import Any

from debit_recovery.graphs.assistant.state import PendingAction, ReviewDecision


def describe_plan(plan: dict[str, Any]) -> str:
    """One Spanish sentence with everything the reviewer approves."""
    if plan["action"] == "schedule_debit_retry":
        text = (
            f"Reintentar el débito de la cuota {plan['installment_number']} del socio "
            f"{plan['member_id']} por {plan['amount_usd']} USD el {plan['scheduled_for']} "
            f"(reintento {plan['retries_used'] + 1} de 2)."
        )
    else:
        text = (
            f"Crear un acuerdo de pago para el socio {plan['member_id']}: "
            f"{plan['failed_installments']} cuotas fallidas por {plan['total_usd']} USD, "
            f"en {plan['installments']} cuotas mensuales de hasta {plan['installment_usd']} "
            f"USD; primer pago hasta el {plan['first_due_on']}."
        )
    if plan["requires_supervisor"]:
        text += " Requiere aprobación de un supervisor."
    return text


def approval_request(pending: PendingAction, error: str | None = None) -> dict[str, Any]:
    """The value passed to ``interrupt()``: what the reviewer's screen shows."""
    request: dict[str, Any] = {
        "type": "action_approval",
        "tool_call_id": pending["tool_call_id"],
        "action": pending["plan"]["action"],
        "summary": describe_plan(pending["plan"]),
        "requires_supervisor": pending["plan"]["requires_supervisor"],
        "plan": pending["plan"],
        "expected_response": {
            "decision": "approve | reject",
            "reviewer": "user name",
            "role": "operator | supervisor",
            "reason": "optional text",
        },
    }
    if error:
        request["error"] = error  # the previous answer was invalid; ask again
    return request


def blocked_reply(violations: list[str]) -> str:
    reasons = "\n".join(f"- {violation}" for violation in violations)
    return f"No puedo proponer esa acción porque incumple las políticas:\n{reasons}"


def rejected_reply(decision: ReviewDecision) -> str:
    reply = f"La acción fue rechazada por {decision.reviewer}; no se ejecutó nada."
    if decision.reason:
        reply += f" Motivo: {decision.reason}"
    return reply
