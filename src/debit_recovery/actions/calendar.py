"""Business-day calendar for scheduling debit retries (policy POL-COB-001).

Rules encoded here:
- at least 3 business days between two debit attempts;
- retries only between day 5 and day 25 of the month;
- never on a weekend or a national holiday.

Limitation: only fixed-date Ecuadorian holidays are listed. Movable holidays
(Carnival, Good Friday) and the government's yearly date shifts are not modelled;
a production system would read them from a maintained holiday table.
"""

from datetime import date, timedelta

MIN_BUSINESS_DAYS_BETWEEN_ATTEMPTS = 3
RETRY_WINDOW_FIRST_DAY = 5
RETRY_WINDOW_LAST_DAY = 25

# (month, day) of fixed-date national holidays in Ecuador.
FIXED_HOLIDAYS = frozenset(
    {
        (1, 1),  # New Year
        (5, 1),  # Labour Day
        (5, 24),  # Battle of Pichincha
        (8, 10),  # First Cry of Independence
        (10, 9),  # Independence of Guayaquil
        (11, 2),  # All Souls' Day
        (11, 3),  # Independence of Cuenca
        (12, 25),  # Christmas
    }
)


def is_business_day(day: date) -> bool:
    return day.weekday() < 5 and (day.month, day.day) not in FIXED_HOLIDAYS


def add_business_days(start: date, days: int) -> date:
    """The date ``days`` business days after ``start`` (``start`` itself not counted)."""
    current = start
    remaining = days
    while remaining > 0:
        current += timedelta(days=1)
        if is_business_day(current):
            remaining -= 1
    return current


def is_allowed_retry_day(day: date) -> bool:
    return RETRY_WINDOW_FIRST_DAY <= day.day <= RETRY_WINDOW_LAST_DAY and is_business_day(day)


def next_retry_date(as_of: date, last_attempt: date) -> date:
    """Earliest allowed retry date: after today, 3 business days after the last attempt,
    moved forward to the next business day inside the day 5-25 window."""
    candidate = max(
        as_of + timedelta(days=1),
        add_business_days(last_attempt, MIN_BUSINESS_DAYS_BETWEEN_ATTEMPTS),
    )
    while not is_allowed_retry_day(candidate):
        candidate += timedelta(days=1)
    return candidate
