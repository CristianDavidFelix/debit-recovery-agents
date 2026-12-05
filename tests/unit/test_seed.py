"""Tests for the synthetic data generator."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from debit_recovery.db.connection import connect
from debit_recovery.db.seed import COOPERATIVES, REFERENCE_DATE, TABLES, seed_database


def _dump_digest(db_path: Path) -> str:
    """Hash of every row in every table, to compare two databases."""
    with closing(sqlite3.connect(db_path)) as conn:
        dump = "\n".join(conn.iterdump())
    return hashlib.sha256(dump.encode()).hexdigest()


def test_same_seed_produces_identical_data(tmp_path: Path) -> None:
    seed_database(tmp_path / "a.db", seed=42)
    seed_database(tmp_path / "b.db", seed=42)

    assert _dump_digest(tmp_path / "a.db") == _dump_digest(tmp_path / "b.db")


def test_different_seed_produces_different_data(tmp_path: Path) -> None:
    seed_database(tmp_path / "a.db", seed=42)
    seed_database(tmp_path / "b.db", seed=7)

    assert _dump_digest(tmp_path / "a.db") != _dump_digest(tmp_path / "b.db")


def test_reseeding_replaces_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "db.db"
    first = seed_database(path, n_members=10)
    second = seed_database(path, n_members=10)

    assert first == second


def test_row_counts(tmp_path: Path) -> None:
    counts = seed_database(tmp_path / "db.db", n_members=60, months=6)

    assert set(counts) == set(TABLES)
    assert counts["cooperatives"] == len(COOPERATIVES)
    assert counts["members"] == 60
    assert counts["debits"] == 60 * 6
    assert counts["calls"] > 0
    assert counts["payment_agreements"] > 0
    assert counts["debit_retries"] == 0  # only the action agent writes retries
    assert counts["action_audit"] == 0
    assert counts["postcall_review_queue"] == 0


def test_referential_integrity(seeded_db_path: Path) -> None:
    with closing(connect(seeded_db_path)) as conn:
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()

    assert violations == []


def test_data_has_the_variety_the_agents_need(seeded_db_path: Path) -> None:
    with closing(connect(seeded_db_path)) as conn:
        statuses = {r[0] for r in conn.execute("SELECT DISTINCT status FROM members")}
        reasons = {r[0] for r in conn.execute("SELECT DISTINCT failure_reason FROM debits")}
        outcomes = {r[0] for r in conn.execute("SELECT DISTINCT outcome FROM calls")}

    assert statuses == {"active", "delinquent", "closed"}
    assert reasons >= {"insufficient_funds", "account_closed", "invalid_account_data"}
    assert outcomes == {
        "promise_to_pay",
        "refused",
        "wrong_number",
        "requested_human",
        "dropped",
        "no_answer",
    }


def test_personal_data_is_clearly_synthetic(seeded_db_path: Path) -> None:
    with closing(connect(seeded_db_path)) as conn:
        rows = conn.execute("SELECT national_id, phone, account_number FROM members").fetchall()

    for row in rows:
        assert row["national_id"].startswith("99")
        assert len(row["national_id"]) == 10
        assert row["phone"].startswith("0900")
        assert len(row["phone"]) == 10
        assert len(row["account_number"]) == 12


def test_calls_respect_contact_hours_and_reference_date(seeded_db_path: Path) -> None:
    with closing(connect(seeded_db_path)) as conn:
        rows = conn.execute("SELECT started_at FROM calls").fetchall()

    for (started_at,) in rows:
        assert "09:00" <= started_at[11:16] <= "17:59"
        assert started_at[:10] <= REFERENCE_DATE.isoformat()


def test_promises_have_amount_and_date(seeded_db_path: Path) -> None:
    with closing(connect(seeded_db_path)) as conn:
        bad = conn.execute(
            """
            SELECT COUNT(*) FROM calls
            WHERE (outcome = 'promise_to_pay')
                  != (promised_amount_cents IS NOT NULL AND promised_on IS NOT NULL)
            """
        ).fetchone()[0]

    assert bad == 0


def test_schema_rejects_failed_debit_without_reason(seeded_db_path: Path) -> None:
    with closing(connect(seeded_db_path)) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO debits (member_id, installment_number, scheduled_on, amount_cents,
                                status, failure_reason)
            VALUES ('M0001', 99, '2026-12-01', 1000, 'failed', NULL)
            """
        )
