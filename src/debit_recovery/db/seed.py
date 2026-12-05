"""Deterministic synthetic data for the credit-union database.

Everything generated here is fake:
- cooperative names are invented;
- people's names come from Faker (locale ``es``) seeded with a fixed value;
- national IDs (cedulas) start with ``99``, a code no Ecuadorian province uses,
  so they can never match a real person's cedula;
- phone numbers use the ``0900`` prefix and are never dialed.

Same seed -> exactly the same rows. Tests and evals depend on that
reproducibility, so every random choice goes through one seeded ``random.Random``
(never the global ``random`` module) and one seeded ``Faker`` instance.
"""

import random
import sqlite3
from contextlib import closing
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

from faker import Faker

from debit_recovery.db.connection import connect, load_schema

DEFAULT_SEED = 42
# "Today" inside the synthetic world. Fixed, so the data does not change with the calendar.
REFERENCE_DATE = date(2026, 11, 30)
COOPERATIVES = ("Cooperativa Andina", "Cooperativa Sierra", "Cooperativa Pacífico")
TABLES = (
    "cooperatives",
    "members",
    "debits",
    "calls",
    "payment_agreements",
    "debit_retries",
    "action_audit",
    "postcall_review_queue",
)

Profile = Literal["reliable", "struggling", "closing"]
FailureReason = Literal["insufficient_funds", "account_closed", "invalid_account_data"]

_PROFILE_WEIGHTS: dict[Profile, int] = {"reliable": 60, "struggling": 30, "closing": 10}
_FAILURE_PROBABILITY: dict[Profile, float] = {
    "reliable": 0.05,
    "struggling": 0.45,
    "closing": 0.20,
}
_CALL_OUTCOME_WEIGHTS: dict[str, int] = {
    "promise_to_pay": 35,
    "no_answer": 20,
    "refused": 15,
    "requested_human": 12,
    "dropped": 10,
    "wrong_number": 8,
}


def seed_database(
    db_path: Path,
    *,
    seed: int = DEFAULT_SEED,
    n_members: int = 60,
    months: int = 6,
) -> dict[str, int]:
    """(Re)create the database at ``db_path`` with synthetic data.

    Returns the number of rows in each table.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)  # always start from an empty file

    # Predictable on purpose: this generates test data, not secrets or tokens.
    rng = random.Random(seed)  # noqa: S311
    fake = Faker("es")
    fake.seed_instance(seed)
    month_starts = _month_starts(REFERENCE_DATE, months)

    with closing(connect(db_path)) as conn:
        conn.executescript(load_schema())
        with conn:  # a single transaction: either all rows are written or none
            conn.executemany(
                "INSERT INTO cooperatives (cooperative_id, name) VALUES (?, ?)",
                list(enumerate(COOPERATIVES, start=1)),
            )
            used_national_ids: set[str] = set()
            for number in range(1, n_members + 1):
                _insert_member(conn, rng, fake, f"M{number:04d}", month_starts, used_national_ids)
        return {table: _count(conn, table) for table in TABLES}


def _count(conn: sqlite3.Connection, table: str) -> int:
    # Table names cannot be SQL parameters; this one comes from the TABLES constant,
    # never from user input, so the f-string is safe here.
    row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()  # noqa: S608
    return int(row[0])


def _month_starts(reference: date, months: int) -> list[date]:
    """First day of each of the last ``months`` months, oldest first."""
    starts: list[date] = []
    year, month = reference.year, reference.month
    for _ in range(months):
        starts.append(date(year, month, 1))
        year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    return starts[::-1]


def _digits(rng: random.Random, length: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(length))


def _unique_national_id(rng: random.Random, used: set[str]) -> str:
    while True:
        candidate = "99" + _digits(rng, 8)
        if candidate not in used:
            used.add(candidate)
            return candidate


def _failure_reason(
    rng: random.Random, profile: Profile, month_index: int, closed_from: int | None
) -> FailureReason | None:
    """Decide whether one monthly debit fails, and why."""
    if closed_from is not None and month_index >= closed_from:
        return "account_closed"
    if rng.random() >= _FAILURE_PROBABILITY[profile]:
        return None
    return "invalid_account_data" if rng.random() < 0.10 else "insufficient_funds"


def _insert_member(
    conn: sqlite3.Connection,
    rng: random.Random,
    fake: Faker,
    member_id: str,
    month_starts: list[date],
    used_national_ids: set[str],
) -> None:
    profile: Profile = rng.choices(list(_PROFILE_WEIGHTS), weights=list(_PROFILE_WEIGHTS.values()))[
        0
    ]
    installment_cents = rng.randrange(40, 401, 5) * 100  # $40.00 .. $400.00
    debit_day = rng.choice((5, 10, 15, 20))
    closed_from = rng.randint(2, len(month_starts) - 1) if profile == "closing" else None

    # Decide every debit first: the member's status depends on the results.
    schedule: list[tuple[int, date, FailureReason | None]] = [
        (index + 1, start.replace(day=debit_day), _failure_reason(rng, profile, index, closed_from))
        for index, start in enumerate(month_starts)
    ]
    recent_failures = sum(1 for _, _, reason in schedule[-3:] if reason is not None)
    if profile == "closing":
        status = "closed"
    elif recent_failures >= 2:
        status = "delinquent"
    else:
        status = "active"

    conn.execute(
        """
        INSERT INTO members (member_id, cooperative_id, full_name, national_id, phone,
                             account_number, monthly_installment_cents, status, joined_on)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            member_id,
            rng.randint(1, len(COOPERATIVES)),
            fake.name(),
            _unique_national_id(rng, used_national_ids),
            "0900" + _digits(rng, 6),
            member_id[1:] + _digits(rng, 8),  # 12 digits; the "0001" prefix makes it unique
            installment_cents,
            status,
            (REFERENCE_DATE - timedelta(days=rng.randint(400, 3000))).isoformat(),
        ),
    )

    failed_amounts: list[int] = []
    for installment_number, scheduled_on, reason in schedule:
        cursor = conn.execute(
            """
            INSERT INTO debits (member_id, installment_number, scheduled_on, amount_cents,
                                status, failure_reason)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                member_id,
                installment_number,
                scheduled_on.isoformat(),
                installment_cents,
                "failed" if reason else "succeeded",
                reason,
            ),
        )
        if reason is not None:
            failed_amounts.append(installment_cents)
            if rng.random() < 0.75:  # not every failure gets a call
                _insert_call(
                    conn, rng, member_id, cursor.lastrowid, scheduled_on, installment_cents
                )

    if len(failed_amounts) >= 3 and profile != "closing" and rng.random() < 0.6:
        created = REFERENCE_DATE - timedelta(days=rng.randint(1, 20))
        conn.execute(
            """
            INSERT INTO payment_agreements (member_id, created_at, total_amount_cents,
                                            installments, first_due_on, status, approved_by)
            VALUES (?, ?, ?, ?, ?, 'active', 'operator:seed')
            """,
            (
                member_id,
                created.isoformat(),
                sum(failed_amounts),
                rng.choice((3, 6)),
                (created + timedelta(days=15)).isoformat(),
            ),
        )


def _insert_call(
    conn: sqlite3.Connection,
    rng: random.Random,
    member_id: str,
    debit_id: int | None,
    debit_date: date,
    amount_cents: int,
) -> None:
    outcome = rng.choices(
        list(_CALL_OUTCOME_WEIGHTS), weights=list(_CALL_OUTCOME_WEIGHTS.values())
    )[0]
    call_day = debit_date + timedelta(days=rng.randint(1, 3))
    # Calls only between 09:00 and 17:59: the (fictional) contact-hours policy.
    started_at = datetime.combine(call_day, time(rng.randint(9, 17), rng.randint(0, 59)))
    match outcome:
        case "no_answer":
            duration = 0
        case "wrong_number":
            duration = rng.randint(15, 40)
        case "dropped":
            duration = rng.randint(5, 60)
        case _:
            duration = rng.randint(60, 420)

    promised_amount = amount_cents if outcome == "promise_to_pay" else None
    promised_on = (
        (call_day + timedelta(days=rng.randint(3, 10))).isoformat()
        if outcome == "promise_to_pay"
        else None
    )
    conn.execute(
        """
        INSERT INTO calls (member_id, debit_id, started_at, duration_seconds, outcome,
                           promised_amount_cents, promised_on)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            member_id,
            debit_id,
            started_at.isoformat(timespec="minutes"),
            duration,
            outcome,
            promised_amount,
            promised_on,
        ),
    )
