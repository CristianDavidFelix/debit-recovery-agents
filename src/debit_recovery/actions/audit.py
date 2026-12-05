"""Append-only audit trail of action decisions (table ``action_audit``).

Who asked for what, what the policy said, who approved or rejected it and why, and
whether it ran. Policy POL-COB-001 requires recording the approver, the date and the
reason; the audit also answers "what is waiting for a reviewer right now?".

Times are real UTC timestamps (when it happened), not the business ``as_of`` date.
Details hold plans and reasons only: no national IDs, phones or account numbers.
"""

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

AuditEvent = Literal[
    "requested", "blocked", "approved", "rejected", "executed", "execution_blocked"
]
ASSISTANT_ACTOR = "assistant"


@dataclass(frozen=True)
class AuditTrail:
    """Identifies the request an audit record belongs to."""

    thread_id: str
    tool_call_id: str


@dataclass(frozen=True)
class AuditRecord:
    recorded_at: str
    thread_id: str
    tool_call_id: str
    action: str
    member_id: str | None
    event: AuditEvent
    actor: str
    detail: dict[str, Any]


def insert_event(
    conn: sqlite3.Connection,
    trail: AuditTrail,
    *,
    action: str,
    member_id: str | None,
    event: AuditEvent,
    actor: str,
    detail: dict[str, Any],
) -> None:
    """Add one record WITHOUT committing, so it can share a transaction with the action."""
    conn.execute(
        """
        INSERT INTO action_audit (recorded_at, thread_id, tool_call_id, action, member_id,
                                  event, actor, detail)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(UTC).isoformat(timespec="seconds"),
            trail.thread_id,
            trail.tool_call_id,
            action,
            member_id,
            event,
            actor,
            json.dumps(detail, ensure_ascii=False, default=str),
        ),
    )


def record_event(
    conn: sqlite3.Connection,
    trail: AuditTrail,
    *,
    action: str,
    member_id: str | None,
    event: AuditEvent,
    actor: str,
    detail: dict[str, Any],
) -> None:
    """Add one record and commit it."""
    with conn:  # commits on success, rolls back on error
        insert_event(
            conn,
            trail,
            action=action,
            member_id=member_id,
            event=event,
            actor=actor,
            detail=detail,
        )


def _to_record(row: sqlite3.Row) -> AuditRecord:
    return AuditRecord(
        recorded_at=row["recorded_at"],
        thread_id=row["thread_id"],
        tool_call_id=row["tool_call_id"],
        action=row["action"],
        member_id=row["member_id"],
        event=row["event"],
        actor=row["actor"],
        detail=json.loads(row["detail"]),
    )


def events_for(conn: sqlite3.Connection, trail: AuditTrail) -> list[AuditRecord]:
    rows = conn.execute(
        """
        SELECT * FROM action_audit
         WHERE thread_id = ? AND tool_call_id = ?
         ORDER BY audit_id
        """,
        (trail.thread_id, trail.tool_call_id),
    ).fetchall()
    return [_to_record(row) for row in rows]


def requests_without_decision(conn: sqlite3.Connection) -> list[AuditRecord]:
    """Requested actions nobody has approved or rejected yet, oldest first."""
    rows = conn.execute(
        """
        SELECT * FROM action_audit AS req
         WHERE req.event = 'requested'
           AND NOT EXISTS (
               SELECT 1 FROM action_audit AS dec
                WHERE dec.thread_id = req.thread_id
                  AND dec.tool_call_id = req.tool_call_id
                  AND dec.event IN ('approved', 'rejected'))
         ORDER BY req.audit_id
        """
    ).fetchall()
    return [_to_record(row) for row in rows]
