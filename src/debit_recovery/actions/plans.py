"""Plan an action and check it against the collection policies, without writing anything.

A plan says exactly what would happen (which debit, which date, how many installments
of how much) and lists every policy rule it would break. The reviewer approves a
plan, not a vague request, and the same functions run again at execution time to
make sure nothing changed in between (see ``execution.py``).

Violation messages are in Spanish because operators read them; each one names the
policy it comes from. Plans are Pydantic models so they travel as JSON in the
approval request.
"""

import math
import sqlite3
from datetime import date, timedelta
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from debit_recovery.actions.calendar import next_retry_date
from debit_recovery.data import queries
from debit_recovery.data.models import MemberStatus, cents_to_usd

# POL-COB-001: debit retries
MAX_RETRIES_PER_DEBIT = 2
RETRY_SUPERVISOR_THRESHOLD_CENTS = 500_00
# POL-COB-002: payment agreements
MIN_FAILED_INSTALLMENTS = 2
MIN_AGREEMENT_INSTALLMENTS = 2
MAX_AGREEMENT_INSTALLMENTS = 6
MAX_AGREEMENT_INSTALLMENTS_LARGE_DEBT = 12
LARGE_DEBT_THRESHOLD_CENTS = 1_500_00
MIN_AGREEMENT_INSTALLMENT_CENTS = 20_00
FIRST_PAYMENT_WITHIN_DAYS = 15
BROKEN_AGREEMENT_COOLDOWN_DAYS = 182  # about 6 months


class RetryPlan(BaseModel):
    action: Literal["schedule_debit_retry"] = "schedule_debit_retry"
    member_id: str
    debit_id: int | None = None
    installment_number: int | None = None
    amount_usd: Decimal | None = None
    retries_used: int = 0
    scheduled_for: date | None = None
    requires_supervisor: bool = False
    violations: list[str] = Field(default_factory=list)


class AgreementPlan(BaseModel):
    action: Literal["create_payment_agreement"] = "create_payment_agreement"
    member_id: str
    failed_installments: int = 0
    total_usd: Decimal = Decimal("0.00")
    installments: int
    installment_usd: Decimal = Decimal("0.00")
    first_due_on: date | None = None
    requires_supervisor: bool = False
    violations: list[str] = Field(default_factory=list)


ActionPlan = RetryPlan | AgreementPlan


def _member_violations(member: MemberStatus | None, member_id: str) -> list[str]:
    if member is None:
        return [f"No existe un socio con el ID {member_id}."]
    violations = []
    if member.status == "closed":
        violations.append("La cuenta del socio está cerrada.")
    if member.has_active_agreement:
        violations.append(
            "El socio ya tiene un acuerdo de pago activo (POL-COB-001 y POL-COB-002)."
        )
    return violations


# ----------------------------------------------------------------------------- retries
def plan_debit_retry(conn: sqlite3.Connection, member_id: str, as_of: date) -> RetryPlan:
    """Retry the member's most recent failed debit that the policy still allows to retry."""
    member = queries.get_member_status(conn, member_id)
    violations = _member_violations(member, member_id)
    if member is None:
        return RetryPlan(member_id=member_id, violations=violations)

    rows = conn.execute(
        """
        SELECT d.debit_id, d.installment_number, d.scheduled_on, d.amount_cents,
               d.failure_reason,
               (SELECT COUNT(*) FROM debit_retries r
                 WHERE r.debit_id = d.debit_id AND r.status != 'cancelled') AS retries_used,
               (SELECT COUNT(*) FROM debit_retries r
                 WHERE r.debit_id = d.debit_id AND r.status = 'scheduled') AS pending,
               (SELECT MAX(r.scheduled_for) FROM debit_retries r
                 WHERE r.debit_id = d.debit_id AND r.status != 'cancelled') AS last_retry
          FROM debits d
         WHERE d.member_id = ? AND d.status = 'failed' AND d.scheduled_on <= ?
         ORDER BY d.scheduled_on DESC
        """,
        (member_id, as_of.isoformat()),
    ).fetchall()

    retryable = [r for r in rows if r["failure_reason"] == "insufficient_funds"]
    candidates = [
        r for r in retryable if r["retries_used"] < MAX_RETRIES_PER_DEBIT and not r["pending"]
    ]
    if not rows:
        violations.append("El socio no tiene débitos fallidos.")
    elif not retryable:
        violations.append(
            "Solo se reintentan débitos fallidos por fondos insuficientes; los de este socio "
            "fallaron por cuenta cerrada o datos de cuenta incorrectos (POL-COB-001)."
        )
    elif not candidates:
        violations.append(
            f"Los débitos del socio ya tienen un reintento programado o alcanzaron el máximo "
            f"de {MAX_RETRIES_PER_DEBIT} reintentos (POL-COB-001)."
        )
    if not candidates:
        return RetryPlan(member_id=member_id, violations=violations)

    debit = candidates[0]
    last_attempt = date.fromisoformat(debit["last_retry"] or debit["scheduled_on"])
    return RetryPlan(
        member_id=member_id,
        debit_id=debit["debit_id"],
        installment_number=debit["installment_number"],
        amount_usd=cents_to_usd(debit["amount_cents"]),
        retries_used=debit["retries_used"],
        scheduled_for=next_retry_date(as_of, last_attempt),
        requires_supervisor=debit["amount_cents"] > RETRY_SUPERVISOR_THRESHOLD_CENTS,
        violations=violations,
    )


# ----------------------------------------------------------------------------- agreements
def plan_payment_agreement(
    conn: sqlite3.Connection, member_id: str, installments: int, as_of: date
) -> AgreementPlan:
    """Spread all of the member's failed installments over ``installments`` monthly payments.

    Payments are not tracked in this demo, so every failed debit counts as unpaid.
    """
    member = queries.get_member_status(conn, member_id)
    violations = _member_violations(member, member_id)
    if member is None:
        return AgreementPlan(member_id=member_id, installments=installments, violations=violations)

    failed = conn.execute(
        """
        SELECT COUNT(*) AS n, COALESCE(SUM(amount_cents), 0) AS total
          FROM debits
         WHERE member_id = ? AND status = 'failed' AND scheduled_on <= ?
        """,
        (member_id, as_of.isoformat()),
    ).fetchone()
    total_cents = failed["total"]

    if failed["n"] < MIN_FAILED_INSTALLMENTS:
        violations.append(
            f"Un acuerdo requiere al menos {MIN_FAILED_INSTALLMENTS} cuotas fallidas; "
            f"el socio tiene {failed['n']} (POL-COB-002)."
        )

    # The breach date is not stored, so the agreement's creation date stands in for it.
    cooldown_start = (as_of - timedelta(days=BROKEN_AGREEMENT_COOLDOWN_DAYS)).isoformat()
    recently_broken = conn.execute(
        """
        SELECT 1 FROM payment_agreements
         WHERE member_id = ? AND status = 'broken' AND created_at >= ?
        """,
        (member_id, cooldown_start),
    ).fetchone()
    if recently_broken:
        violations.append(
            "El socio incumplió un acuerdo en los últimos 6 meses; no se puede ofrecer "
            "uno nuevo (POL-COB-002)."
        )

    large_debt = total_cents > LARGE_DEBT_THRESHOLD_CENTS
    max_installments = (
        MAX_AGREEMENT_INSTALLMENTS_LARGE_DEBT if large_debt else MAX_AGREEMENT_INSTALLMENTS
    )
    if not MIN_AGREEMENT_INSTALLMENTS <= installments <= max_installments:
        violations.append(
            f"Para una deuda de {cents_to_usd(total_cents)} USD el acuerdo debe tener entre "
            f"{MIN_AGREEMENT_INSTALLMENTS} y {max_installments} cuotas (POL-COB-002)."
        )

    installment_cents = math.ceil(total_cents / installments) if installments > 0 else 0
    if total_cents and installment_cents < MIN_AGREEMENT_INSTALLMENT_CENTS:
        violations.append(
            f"La cuota resultante ({cents_to_usd(installment_cents)} USD) es menor que el "
            f"mínimo de {cents_to_usd(MIN_AGREEMENT_INSTALLMENT_CENTS)} USD (POL-COB-002)."
        )

    return AgreementPlan(
        member_id=member_id,
        failed_installments=failed["n"],
        total_usd=cents_to_usd(total_cents),
        installments=installments,
        installment_usd=cents_to_usd(installment_cents),
        first_due_on=as_of + timedelta(days=FIRST_PAYMENT_WITHIN_DAYS),
        requires_supervisor=installments > MAX_AGREEMENT_INSTALLMENTS,
        violations=violations,
    )
