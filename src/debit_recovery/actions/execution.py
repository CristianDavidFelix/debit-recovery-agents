"""Execute an APPROVED plan: the only code in the project that writes collection actions.

Between the approval request and the human's answer, minutes or hours can pass and
the data can change (another operator schedules the same retry, the member signs an
agreement). So execution:

1. opens a write transaction (``BEGIN IMMEDIATE``: no other writer can interleave);
2. plans again from the current data;
3. executes only if the fresh plan is IDENTICAL to the approved one, otherwise it
   refuses and the action must be requested and reviewed again;
4. records who approved it (``role:reviewer``) and, given an ``AuditTrail``, writes
   the "executed" audit record IN THE SAME TRANSACTION: the action and its record
   are committed together or not at all. A blocked execution is audited too.

This closes the "time of check to time of use" gap: what runs is exactly what a
person saw and approved.
"""

import sqlite3
from datetime import date

from debit_recovery.actions.audit import AuditTrail, insert_event, record_event
from debit_recovery.actions.plans import (
    ActionPlan,
    AgreementPlan,
    RetryPlan,
    plan_debit_retry,
    plan_payment_agreement,
)

PLAN_CHANGED = (
    "Los datos del socio cambiaron desde la aprobación; hay que solicitar y revisar "
    "la acción de nuevo."
)


class ActionBlockedError(Exception):
    """The approved plan can no longer be executed as approved."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def _replan(conn: sqlite3.Connection, approved: ActionPlan, as_of: date) -> ActionPlan:
    if isinstance(approved, RetryPlan):
        return plan_debit_retry(conn, approved.member_id, as_of)
    return plan_payment_agreement(conn, approved.member_id, approved.installments, as_of)


def execute_plan(
    conn: sqlite3.Connection,
    approved: ActionPlan,
    *,
    as_of: date,
    approved_by: str,
    trail: AuditTrail | None = None,
) -> int:
    """Write the approved action and return the new row's ID.

    Raises ``ActionBlockedError`` if the plan breaks a policy or no longer matches
    the current data. Nothing but the "execution_blocked" audit record is written
    in that case.
    """
    try:
        if approved.violations:
            raise ActionBlockedError(approved.violations)
        row_id = _execute_in_transaction(conn, approved, as_of, approved_by, trail)
    except ActionBlockedError as error:
        if trail is not None:
            record_event(
                conn,
                trail,
                action=approved.action,
                member_id=approved.member_id,
                event="execution_blocked",
                actor=approved_by,
                detail={"reasons": error.reasons},
            )
        raise
    return row_id


def _execute_in_transaction(
    conn: sqlite3.Connection,
    approved: ActionPlan,
    as_of: date,
    approved_by: str,
    trail: AuditTrail | None,
) -> int:
    conn.execute("BEGIN IMMEDIATE")
    try:
        fresh = _replan(conn, approved, as_of)
        if fresh != approved:
            raise ActionBlockedError(fresh.violations or [PLAN_CHANGED])
        row_id = _insert(conn, approved, as_of=as_of, approved_by=approved_by)
        if trail is not None:
            insert_event(
                conn,
                trail,
                action=approved.action,
                member_id=approved.member_id,
                event="executed",
                actor=approved_by,
                detail={"row_id": row_id},
            )
    except BaseException:
        conn.rollback()
        raise
    conn.commit()
    return row_id


def _insert(conn: sqlite3.Connection, plan: ActionPlan, *, as_of: date, approved_by: str) -> int:
    if isinstance(plan, RetryPlan):
        if plan.debit_id is None or plan.scheduled_for is None:  # excluded by violations
            raise ActionBlockedError(plan.violations or [PLAN_CHANGED])
        cursor = conn.execute(
            """
            INSERT INTO debit_retries (debit_id, scheduled_for, status, approved_by, created_at)
            VALUES (?, ?, 'scheduled', ?, ?)
            """,
            (plan.debit_id, plan.scheduled_for.isoformat(), approved_by, as_of.isoformat()),
        )
    else:
        cursor = _insert_agreement(conn, plan, as_of=as_of, approved_by=approved_by)
    if cursor.lastrowid is None:  # pragma: no cover - SQLite always sets it after INSERT
        raise RuntimeError("INSERT did not return a row ID")
    return cursor.lastrowid


def _insert_agreement(
    conn: sqlite3.Connection, plan: AgreementPlan, *, as_of: date, approved_by: str
) -> sqlite3.Cursor:
    if plan.first_due_on is None:  # pragma: no cover - always set for a known member
        raise ActionBlockedError([PLAN_CHANGED])
    total_cents = int(plan.total_usd * 100)
    return conn.execute(
        """
        INSERT INTO payment_agreements (member_id, created_at, total_amount_cents,
                                        installments, first_due_on, status, approved_by)
        VALUES (?, ?, ?, ?, ?, 'active', ?)
        """,
        (
            plan.member_id,
            as_of.isoformat(),
            total_cents,
            plan.installments,
            plan.first_due_on.isoformat(),
            approved_by,
        ),
    )
