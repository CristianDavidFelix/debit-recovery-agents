"""Predefined, parameterized read queries (the only SQL the data agent can run).

Every value from outside reaches SQLite as a ``?`` parameter, never through string
formatting, so input like ``"M0001' OR '1'='1"`` is just a member ID that does not
exist. See docs/adr/0001-parameterized-tools-over-text-to-sql.md.

These functions know nothing about LangChain: they take a connection and return
typed models, so they can be tested and reused (API, evals) on their own.
"""

import sqlite3
from datetime import date

from debit_recovery.data.models import (
    CallOutcome,
    FailedDebit,
    FailedDebitsReport,
    MemberStatus,
    cents_to_usd,
)


def member_exists(conn: sqlite3.Connection, member_id: str) -> bool:
    row = conn.execute("SELECT 1 FROM members WHERE member_id = ?", (member_id,)).fetchone()
    return row is not None


def get_member_status(conn: sqlite3.Connection, member_id: str) -> MemberStatus | None:
    """Profile and debt summary of one member, or None if the ID does not exist."""
    row = conn.execute(
        """
        SELECT m.member_id,
               m.full_name,
               c.name AS cooperative,
               m.status,
               m.account_number,
               m.monthly_installment_cents,
               (SELECT COUNT(*) FROM debits d
                 WHERE d.member_id = m.member_id AND d.status = 'failed') AS failed_count,
               (SELECT COALESCE(SUM(d.amount_cents), 0) FROM debits d
                 WHERE d.member_id = m.member_id AND d.status = 'failed') AS failed_cents,
               EXISTS (SELECT 1 FROM payment_agreements a
                        WHERE a.member_id = m.member_id AND a.status = 'active') AS has_agreement
          FROM members m
          JOIN cooperatives c ON c.cooperative_id = m.cooperative_id
         WHERE m.member_id = ?
        """,
        (member_id,),
    ).fetchone()
    if row is None:
        return None
    return MemberStatus(
        member_id=row["member_id"],
        full_name=row["full_name"],
        cooperative=row["cooperative"],
        status=row["status"],
        account_last4=row["account_number"][-4:],
        monthly_installment_usd=cents_to_usd(row["monthly_installment_cents"]),
        failed_debits_total=row["failed_count"],
        failed_amount_total_usd=cents_to_usd(row["failed_cents"]),
        has_active_agreement=bool(row["has_agreement"]),
    )


def window_start(as_of: date, months: int) -> date:
    """First day of the window that covers the current month and the ``months - 1`` before.

    window_start(date(2026, 11, 30), 3) -> date(2026, 9, 1)
    """
    if months < 1:
        raise ValueError("months must be >= 1")
    month_index = as_of.year * 12 + (as_of.month - 1) - (months - 1)
    return date(month_index // 12, month_index % 12 + 1, 1)


def get_failed_debits(
    conn: sqlite3.Connection, member_id: str, months: int, as_of: date
) -> FailedDebitsReport:
    """Failed debits of a member in the last ``months`` calendar months up to ``as_of``."""
    start = window_start(as_of, months)
    rows = conn.execute(
        """
        SELECT debit_id, installment_number, scheduled_on, amount_cents, failure_reason
          FROM debits
         WHERE member_id = ?
           AND status = 'failed'
           AND scheduled_on BETWEEN ? AND ?
         ORDER BY scheduled_on
        """,
        (member_id, start.isoformat(), as_of.isoformat()),
    ).fetchall()
    debits = [
        FailedDebit(
            debit_id=r["debit_id"],
            installment_number=r["installment_number"],
            scheduled_on=r["scheduled_on"],
            amount_usd=cents_to_usd(r["amount_cents"]),
            failure_reason=r["failure_reason"],
        )
        for r in rows
    ]
    return FailedDebitsReport(
        member_id=member_id,
        window_start=start,
        window_end=as_of,
        failed_debits=debits,
        total_failed_usd=cents_to_usd(sum(r["amount_cents"] for r in rows)),
    )


def get_last_call_outcome(conn: sqlite3.Connection, member_id: str) -> CallOutcome | None:
    """Most recent collection call to a member, or None if they were never called."""
    row = conn.execute(
        """
        SELECT call_id, started_at, duration_seconds, outcome,
               promised_amount_cents, promised_on, summary
          FROM calls
         WHERE member_id = ?
         ORDER BY started_at DESC, call_id DESC
         LIMIT 1
        """,
        (member_id,),
    ).fetchone()
    if row is None:
        return None
    promised = row["promised_amount_cents"]
    return CallOutcome(
        call_id=row["call_id"],
        started_at=row["started_at"],
        duration_seconds=row["duration_seconds"],
        outcome=row["outcome"],
        promised_amount_usd=cents_to_usd(promised) if promised is not None else None,
        promised_on=row["promised_on"],
        summary=row["summary"],
    )
