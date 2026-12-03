"""Tests for the parameterized query layer (no LangChain involved)."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from debit_recovery.data import queries
from debit_recovery.data.models import cents_to_usd
from debit_recovery.db.connection import connect
from debit_recovery.db.seed import REFERENCE_DATE


@pytest.fixture
def conn(seeded_db_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(connect(seeded_db_path, read_only=True)) as connection:
        yield connection


def _member_with(conn: sqlite3.Connection, where: str) -> str:
    """Pick a member ID from the seeded data that satisfies a condition."""
    row = conn.execute(f"SELECT member_id FROM members m WHERE {where} LIMIT 1").fetchone()  # noqa: S608
    assert row is not None, f"seed data has no member where {where}"
    return str(row[0])


def test_cents_to_usd_keeps_exact_cents() -> None:
    assert cents_to_usd(12345) == Decimal("123.45")
    assert str(cents_to_usd(4000)) == "40.00"


def test_member_status_matches_raw_data(conn: sqlite3.Connection) -> None:
    member_id = _member_with(conn, "status = 'delinquent'")
    raw_failed = conn.execute(
        "SELECT COUNT(*), SUM(amount_cents) FROM debits WHERE member_id = ? AND status = 'failed'",
        (member_id,),
    ).fetchone()

    status = queries.get_member_status(conn, member_id)

    assert status is not None
    assert status.status == "delinquent"
    assert status.failed_debits_total == raw_failed[0]
    assert status.failed_amount_total_usd == cents_to_usd(raw_failed[1])
    assert len(status.account_last4) == 4


def test_member_status_excludes_sensitive_fields(conn: sqlite3.Connection) -> None:
    status = queries.get_member_status(conn, "M0001")

    assert status is not None
    dumped = status.model_dump()
    assert "national_id" not in dumped
    assert "phone" not in dumped
    assert "account_number" not in dumped


def test_unknown_member_returns_none(conn: sqlite3.Connection) -> None:
    assert queries.get_member_status(conn, "M9999") is None
    assert queries.get_last_call_outcome(conn, "M9999") is None
    assert not queries.member_exists(conn, "M9999")


def test_sql_injection_attempt_is_just_a_missing_id(conn: sqlite3.Connection) -> None:
    assert queries.get_member_status(conn, "M0001' OR '1'='1") is None


@pytest.mark.parametrize(
    ("as_of", "months", "expected"),
    [
        (date(2026, 11, 30), 1, date(2026, 11, 1)),
        (date(2026, 11, 30), 3, date(2026, 9, 1)),
        (date(2026, 2, 15), 3, date(2025, 12, 1)),  # crosses a year boundary
        (date(2026, 1, 1), 12, date(2025, 2, 1)),
    ],
)
def test_window_start(as_of: date, months: int, expected: date) -> None:
    assert queries.window_start(as_of, months) == expected


def test_window_start_rejects_zero_months() -> None:
    with pytest.raises(ValueError, match="months"):
        queries.window_start(date(2026, 11, 30), 0)


def test_failed_debits_respect_the_window(conn: sqlite3.Connection) -> None:
    member_id = _member_with(
        conn,
        "(SELECT COUNT(*) FROM debits d WHERE d.member_id = m.member_id AND status='failed') >= 3",
    )

    all_months = queries.get_failed_debits(conn, member_id, 12, REFERENCE_DATE)
    last_month = queries.get_failed_debits(conn, member_id, 1, REFERENCE_DATE)

    assert len(all_months.failed_debits) >= 3
    assert len(last_month.failed_debits) <= 1
    assert all(d.scheduled_on >= last_month.window_start for d in last_month.failed_debits)
    assert all_months.total_failed_usd == sum(d.amount_usd for d in all_months.failed_debits)


def test_last_call_is_the_most_recent(conn: sqlite3.Connection) -> None:
    member_id = _member_with(
        conn, "(SELECT COUNT(*) FROM calls c WHERE c.member_id = m.member_id) >= 2"
    )
    latest = conn.execute(
        "SELECT MAX(started_at) FROM calls WHERE member_id = ?", (member_id,)
    ).fetchone()[0]

    call = queries.get_last_call_outcome(conn, member_id)

    assert call is not None
    assert call.started_at.isoformat(timespec="minutes") == latest


def test_promise_to_pay_includes_amount_and_date(conn: sqlite3.Connection) -> None:
    member_id = _member_with(
        conn,
        """(SELECT outcome FROM calls c WHERE c.member_id = m.member_id
            ORDER BY started_at DESC LIMIT 1) = 'promise_to_pay'""",
    )

    call = queries.get_last_call_outcome(conn, member_id)

    assert call is not None
    assert call.outcome == "promise_to_pay"
    assert call.promised_amount_usd is not None
    assert call.promised_on is not None


def test_read_only_connection_rejects_writes(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM members")


def test_read_only_connection_to_missing_file_explains_how_to_fix(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"seed_db\.py"):
        connect(tmp_path / "missing.db", read_only=True)
