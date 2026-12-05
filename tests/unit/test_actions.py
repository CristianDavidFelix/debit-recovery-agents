"""Tests for planning and executing collection actions against the synthetic database.

Members used (seed=42, as of 2026-11-30):
- M0008: 2 failed debits (insufficient funds), USD 460, no agreement -> both actions OK
- M0058: 1 failed debit -> retry OK, agreement blocked (needs 2)
- M0001: active agreement -> both blocked
- M0005: closed account -> both blocked
- M0048: closed, only "account closed" failures -> nothing retryable
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from debit_recovery.actions import (
    ActionBlockedError,
    execute_plan,
    plan_debit_retry,
    plan_payment_agreement,
)
from debit_recovery.db.connection import connect
from debit_recovery.db.seed import REFERENCE_DATE
from debit_recovery.tools.action_tools import plan_for_call

AS_OF = REFERENCE_DATE  # 2026-11-30


@pytest.fixture
def conn(writable_db_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(connect(writable_db_path)) as connection:
        yield connection


# ----------------------------------------------------------------------------- retry plans
def test_retry_plan_for_an_eligible_member(conn: sqlite3.Connection) -> None:
    plan = plan_debit_retry(conn, "M0008", AS_OF)

    assert plan.violations == []
    assert plan.amount_usd == Decimal("230.00")
    assert plan.scheduled_for == date(2026, 12, 7)  # next business day in the 5-25 window
    assert plan.retries_used == 0
    assert not plan.requires_supervisor


@pytest.mark.parametrize(
    ("member_id", "expected"),
    [
        ("M0001", "acuerdo de pago activo"),
        ("M0005", "cerrada"),
        ("M0048", "fondos insuficientes"),
        ("M0099", "No existe"),
    ],
)
def test_retry_plan_reports_policy_violations(
    conn: sqlite3.Connection, member_id: str, expected: str
) -> None:
    plan = plan_debit_retry(conn, member_id, AS_OF)

    assert any(expected in violation for violation in plan.violations)


def test_a_debit_is_retried_at_most_twice(conn: sqlite3.Connection) -> None:
    for _ in range(4):  # M0008 has two retryable debits, two retries each
        plan = plan_debit_retry(conn, "M0008", AS_OF)
        execute_plan(conn, plan, as_of=AS_OF, approved_by="operator:test")
        conn.execute("UPDATE debit_retries SET status = 'executed'")
        conn.commit()

    plan = plan_debit_retry(conn, "M0008", AS_OF)

    assert any("máximo de 2 reintentos" in v for v in plan.violations)


def test_retry_above_500_usd_requires_a_supervisor(conn: sqlite3.Connection) -> None:
    conn.execute("UPDATE debits SET amount_cents = 600_00 WHERE member_id = 'M0008'")

    assert plan_debit_retry(conn, "M0008", AS_OF).requires_supervisor


# ----------------------------------------------------------------------------- agreement plans
def test_agreement_plan_for_an_eligible_member(conn: sqlite3.Connection) -> None:
    plan = plan_payment_agreement(conn, "M0008", 3, AS_OF)

    assert plan.violations == []
    assert plan.total_usd == Decimal("460.00")
    assert plan.installment_usd == Decimal("153.34")  # rounded up: never under-collects
    assert plan.first_due_on == date(2026, 12, 15)  # within 15 days


@pytest.mark.parametrize(
    ("member_id", "installments", "expected"),
    [
        ("M0058", 3, "al menos 2 cuotas fallidas"),
        ("M0001", 3, "acuerdo de pago activo"),
        ("M0005", 3, "cerrada"),
        ("M0008", 1, "entre 2 y 6 cuotas"),
        ("M0008", 8, "entre 2 y 6 cuotas"),  # 12 only for debts above USD 1,500
        ("M0099", 3, "No existe"),
    ],
)
def test_agreement_plan_reports_policy_violations(
    conn: sqlite3.Connection, member_id: str, installments: int, expected: str
) -> None:
    plan = plan_payment_agreement(conn, member_id, installments, AS_OF)

    assert any(expected in violation for violation in plan.violations)


def test_agreement_installment_must_be_at_least_20_usd(conn: sqlite3.Connection) -> None:
    conn.execute("UPDATE debits SET amount_cents = 30_00 WHERE member_id = 'M0008'")

    plan = plan_payment_agreement(conn, "M0008", 6, AS_OF)  # USD 60 / 6 = USD 10

    assert any("mínimo de 20.00 USD" in v for v in plan.violations)


def test_large_debt_allows_12_installments_with_a_supervisor(conn: sqlite3.Connection) -> None:
    conn.execute("UPDATE debits SET amount_cents = 800_00 WHERE member_id = 'M0008'")

    plan = plan_payment_agreement(conn, "M0008", 12, AS_OF)  # USD 1,600 total

    assert plan.violations == []
    assert plan.requires_supervisor


def test_recently_broken_agreement_blocks_a_new_one(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        INSERT INTO payment_agreements (member_id, created_at, total_amount_cents,
                                        installments, first_due_on, status, approved_by)
        VALUES ('M0008', '2026-09-01', 10000, 2, '2026-09-15', 'broken', 'operator:test')
        """
    )

    plan = plan_payment_agreement(conn, "M0008", 3, AS_OF)

    assert any("incumplió un acuerdo" in v for v in plan.violations)


# ----------------------------------------------------------------------------- execution
def test_execute_retry_writes_the_approved_plan(conn: sqlite3.Connection) -> None:
    plan = plan_debit_retry(conn, "M0008", AS_OF)

    retry_id = execute_plan(conn, plan, as_of=AS_OF, approved_by="operator:ana")

    row = conn.execute("SELECT * FROM debit_retries WHERE retry_id = ?", (retry_id,)).fetchone()
    assert (row["debit_id"], row["scheduled_for"], row["status"], row["approved_by"]) == (
        plan.debit_id,
        "2026-12-07",
        "scheduled",
        "operator:ana",
    )


def test_execute_agreement_writes_the_approved_plan(conn: sqlite3.Connection) -> None:
    plan = plan_payment_agreement(conn, "M0008", 3, AS_OF)

    agreement_id = execute_plan(conn, plan, as_of=AS_OF, approved_by="supervisor:eva")

    row = conn.execute(
        "SELECT * FROM payment_agreements WHERE agreement_id = ?", (agreement_id,)
    ).fetchone()
    assert (row["member_id"], row["total_amount_cents"], row["installments"]) == (
        "M0008",
        460_00,
        3,
    )
    assert row["status"] == "active"
    assert row["approved_by"] == "supervisor:eva"


def test_plan_with_violations_is_never_executed(conn: sqlite3.Connection) -> None:
    plan = plan_debit_retry(conn, "M0001", AS_OF)

    with pytest.raises(ActionBlockedError, match="acuerdo de pago activo"):
        execute_plan(conn, plan, as_of=AS_OF, approved_by="operator:ana")


def test_plan_that_changed_after_approval_is_not_executed(conn: sqlite3.Connection) -> None:
    approved = plan_payment_agreement(conn, "M0008", 3, AS_OF)
    # While the reviewer was deciding, someone else registered an agreement.
    execute_plan(conn, approved, as_of=AS_OF, approved_by="operator:other")

    with pytest.raises(ActionBlockedError, match="acuerdo de pago activo"):
        execute_plan(conn, approved, as_of=AS_OF, approved_by="operator:ana")

    count = conn.execute("SELECT COUNT(*) FROM payment_agreements WHERE member_id = 'M0008'")
    assert count.fetchone()[0] == 1  # the second execution wrote nothing


def test_retry_approved_twice_is_executed_once(conn: sqlite3.Connection) -> None:
    approved = plan_debit_retry(conn, "M0008", AS_OF)
    execute_plan(conn, approved, as_of=AS_OF, approved_by="operator:ana")

    # The fresh plan now targets the other debit: no violation, but not what was approved.
    with pytest.raises(ActionBlockedError, match="cambiaron desde la aprobación"):
        execute_plan(conn, approved, as_of=AS_OF, approved_by="operator:ana")


def test_plan_for_call_rejects_unknown_tools(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="Unknown action tool"):
        plan_for_call(conn, "delete_member", {"member_id": "M0008"}, AS_OF)


def test_plan_for_call_validates_arguments_like_the_tool(conn: sqlite3.Connection) -> None:
    plan = plan_for_call(conn, "create_payment_agreement", {"member_id": " m0008 "}, AS_OF)

    assert (plan.member_id, plan.installments) == ("M0008", 3)
    with pytest.raises(ValueError, match="Invalid arguments"):
        plan_for_call(conn, "schedule_debit_retry", {"member_id": "8"}, AS_OF)
