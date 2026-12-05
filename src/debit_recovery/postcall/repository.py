"""Database access of the post-call pipeline: saved calls and the review queue.

The graph nodes and the review CLI both write through these functions, so a call
saved by the pipeline and one saved by a human reviewer go through the same INSERT.
Functions take an open connection and do not commit: the caller owns the transaction.
"""

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from debit_recovery.guardrails import mask_pii
from debit_recovery.postcall.models import CallAnalysis, CallRecord

QueueReason = Literal["invalid_input", "validation_failed"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def already_received(conn: sqlite3.Connection, external_call_id: str) -> bool:
    """True if the call was received before: saved, waiting for review, or reviewed and
    dismissed. Webhooks are delivered at least once; a re-delivery must change nothing."""
    row = conn.execute(
        """
        SELECT 1 FROM calls WHERE external_call_id = ?
        UNION ALL
        SELECT 1 FROM postcall_review_queue WHERE external_call_id = ?
        """,
        (external_call_id, external_call_id),
    ).fetchone()
    return row is not None


def insert_call(conn: sqlite3.Connection, call: CallRecord, analysis: CallAnalysis) -> int | None:
    """Save an analysed call. Returns its row ID, or None if it was already saved."""
    debit = conn.execute(
        """
        SELECT debit_id FROM debits
         WHERE member_id = ? AND status = 'failed' AND scheduled_on <= ?
         ORDER BY scheduled_on DESC LIMIT 1
        """,
        (call.member_id, call.started_at.date().isoformat()),
    ).fetchone()  # the debit this call was about: the latest failure before the call
    amount = analysis.promised_amount_usd
    cursor = conn.execute(
        """
        INSERT INTO calls (external_call_id, member_id, debit_id, started_at,
                           duration_seconds, outcome, promised_amount_cents,
                           promised_on, summary, needs_human_followup)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (external_call_id) DO NOTHING
        """,
        (
            call.external_call_id,
            call.member_id,
            debit["debit_id"] if debit else None,
            call.started_at.isoformat(timespec="minutes"),
            call.duration_seconds,
            analysis.outcome,
            int(amount * 100) if amount is not None else None,
            analysis.promised_on.isoformat() if analysis.promised_on else None,
            analysis.summary.strip(),
            int(analysis.needs_human_followup),
        ),
    )
    return cursor.lastrowid if cursor.rowcount else None


def masked_call(call: CallRecord) -> CallRecord:
    """The call with personal data masked in every turn: what the queue stores."""
    turns = [t.model_copy(update={"text": mask_pii(t.text)}) for t in call.transcript]
    return call.model_copy(update={"transcript": turns})


def enqueue(
    conn: sqlite3.Connection,
    call: CallRecord,
    *,
    reason: QueueReason,
    issues: list[str],
    analysis: CallAnalysis | None,
) -> int | None:
    """Queue a call for human review. Returns the review ID, or None if the call was
    already queued (``external_call_id`` is UNIQUE in the queue)."""
    cursor = conn.execute(
        """
        INSERT INTO postcall_review_queue (external_call_id, member_id, queued_at, reason,
                                           issues, analysis, call)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT DO NOTHING
        """,
        (
            call.external_call_id,
            call.member_id,
            _now(),
            reason,
            json.dumps(issues, ensure_ascii=False),
            analysis.model_dump_json() if analysis else None,
            masked_call(call).model_dump_json(),
        ),
    )
    return cursor.lastrowid if cursor.rowcount else None


@dataclass(frozen=True)
class QueuedCall:
    review_id: int
    queued_at: str
    reason: QueueReason
    issues: list[str]
    analysis: CallAnalysis | None
    call: CallRecord  # transcript masked
    status: str
    resolution: str | None
    resolved_by: str | None


def _to_queued(row: sqlite3.Row) -> QueuedCall:
    return QueuedCall(
        review_id=row["review_id"],
        queued_at=row["queued_at"],
        reason=row["reason"],
        issues=json.loads(row["issues"]),
        analysis=CallAnalysis.model_validate_json(row["analysis"]) if row["analysis"] else None,
        call=CallRecord.model_validate_json(row["call"]),
        status=row["status"],
        resolution=row["resolution"],
        resolved_by=row["resolved_by"],
    )


def pending_reviews(conn: sqlite3.Connection) -> list[QueuedCall]:
    rows = conn.execute(
        "SELECT * FROM postcall_review_queue WHERE status = 'pending' ORDER BY review_id"
    ).fetchall()
    return [_to_queued(row) for row in rows]


def get_review(conn: sqlite3.Connection, review_id: int) -> QueuedCall | None:
    row = conn.execute(
        "SELECT * FROM postcall_review_queue WHERE review_id = ?", (review_id,)
    ).fetchone()
    return _to_queued(row) if row else None


def mark_resolved(
    conn: sqlite3.Connection,
    review_id: int,
    *,
    resolution: Literal["saved", "dismissed"],
    resolved_by: str,
) -> bool:
    """Close a pending review. False if it does not exist or is already resolved."""
    cursor = conn.execute(
        """
        UPDATE postcall_review_queue
           SET status = 'resolved', resolution = ?, resolved_by = ?, resolved_at = ?
         WHERE review_id = ? AND status = 'pending'
        """,
        (resolution, resolved_by, _now(), review_id),
    )
    return cursor.rowcount == 1
