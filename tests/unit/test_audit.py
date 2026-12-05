"""Tests for the append-only audit trail."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from debit_recovery.actions import (
    ActionBlockedError,
    AuditTrail,
    execute_plan,
    plan_debit_retry,
)
from debit_recovery.actions.audit import events_for, record_event, requests_without_decision
from debit_recovery.db.connection import connect
from debit_recovery.db.seed import REFERENCE_DATE

TRAIL = AuditTrail(thread_id="thread-1", tool_call_id="call-1")


@pytest.fixture
def conn(writable_db_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(connect(writable_db_path)) as connection:
        yield connection


def _record(conn: sqlite3.Connection, event: str, trail: AuditTrail = TRAIL) -> None:
    record_event(
        conn,
        trail,
        action="schedule_debit_retry",
        member_id="M0008",
        event=event,  # type: ignore[arg-type]
        actor="assistant",
        detail={"note": "x"},
    )


def test_events_are_stored_in_order_with_their_details(conn: sqlite3.Connection) -> None:
    _record(conn, "requested")
    _record(conn, "approved")

    events = events_for(conn, TRAIL)

    assert [e.event for e in events] == ["requested", "approved"]
    assert events[0].detail == {"note": "x"}
    assert events[0].recorded_at.endswith("+00:00")  # UTC


@pytest.mark.parametrize(
    "statement",
    ["UPDATE action_audit SET actor = 'someone else'", "DELETE FROM action_audit"],
)
def test_audit_log_is_append_only(conn: sqlite3.Connection, statement: str) -> None:
    _record(conn, "requested")

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute(statement)


def test_requests_without_decision(conn: sqlite3.Connection) -> None:
    decided = AuditTrail("thread-2", "call-1")  # same call ID, different thread
    _record(conn, "requested")
    _record(conn, "requested", decided)
    _record(conn, "rejected", decided)

    pending = requests_without_decision(conn)

    assert [(p.thread_id, p.tool_call_id) for p in pending] == [("thread-1", "call-1")]


def test_execution_and_its_audit_record_are_written_together(conn: sqlite3.Connection) -> None:
    plan = plan_debit_retry(conn, "M0008", REFERENCE_DATE)

    retry_id = execute_plan(
        conn, plan, as_of=REFERENCE_DATE, approved_by="operator:ana", trail=TRAIL
    )

    [event] = events_for(conn, TRAIL)
    assert (event.event, event.actor, event.detail) == (
        "executed",
        "operator:ana",
        {"row_id": retry_id},
    )


def test_blocked_execution_is_audited_and_writes_nothing_else(conn: sqlite3.Connection) -> None:
    plan = plan_debit_retry(conn, "M0001", REFERENCE_DATE)  # active agreement

    with pytest.raises(ActionBlockedError):
        execute_plan(conn, plan, as_of=REFERENCE_DATE, approved_by="operator:ana", trail=TRAIL)

    [event] = events_for(conn, TRAIL)
    assert event.event == "execution_blocked"
    assert "acuerdo de pago activo" in event.detail["reasons"][0]
    assert conn.execute("SELECT COUNT(*) FROM debit_retries").fetchone()[0] == 0
