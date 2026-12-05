"""Tests for the retry calendar (POL-COB-001 dates)."""

from datetime import date

import pytest

from debit_recovery.actions.calendar import (
    add_business_days,
    is_allowed_retry_day,
    is_business_day,
    next_retry_date,
)


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 12, 4), True),  # Friday
        (date(2026, 12, 5), False),  # Saturday
        (date(2026, 12, 6), False),  # Sunday
        (date(2026, 12, 25), False),  # Christmas, a Friday
        (date(2026, 11, 2), False),  # All Souls' Day, a Monday
    ],
)
def test_is_business_day(day: date, expected: bool) -> None:
    assert is_business_day(day) is expected


def test_add_business_days_skips_weekends_and_holidays() -> None:
    # Thu 2026-12-24 + 3 business days: Mon 28, Tue 29, Wed 30 (Fri 25 is Christmas).
    assert add_business_days(date(2026, 12, 24), 3) == date(2026, 12, 30)


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 12, 4), False),  # day 4: before the window
        (date(2026, 12, 7), True),  # Monday, day 7
        (date(2026, 12, 25), False),  # day 25 but a holiday
        (date(2026, 12, 28), False),  # Monday, after the window
    ],
)
def test_is_allowed_retry_day(day: date, expected: bool) -> None:
    assert is_allowed_retry_day(day) is expected


def test_next_retry_date_moves_into_the_day_5_to_25_window() -> None:
    # Old failure: the earliest date is tomorrow (Dec 1), outside the window until
    # Sat Dec 5, so the first allowed day is Monday Dec 7.
    assert next_retry_date(as_of=date(2026, 11, 30), last_attempt=date(2026, 10, 5)) == date(
        2026, 12, 7
    )


def test_next_retry_date_waits_three_business_days_after_the_last_attempt() -> None:
    # Last attempt Thu Dec 10 -> 3 business days later is Tue Dec 15.
    assert next_retry_date(as_of=date(2026, 12, 10), last_attempt=date(2026, 12, 10)) == date(
        2026, 12, 15
    )


def test_next_retry_date_rolls_over_to_next_month() -> None:
    # After Dec 25 the window is closed until Tue Jan 5 (Jan 1 holiday, 2-4 outside).
    assert next_retry_date(as_of=date(2026, 12, 24), last_attempt=date(2026, 12, 20)) == date(
        2027, 1, 5
    )
