"""Human resolution of calls in the review queue.

A reviewer reads the (masked) transcript and either saves a corrected analysis or
dismisses the item. A human's analysis passes the SAME validation as the model's:
people make typos too, and ``calls`` must only ever hold consistent data.
"""

import sqlite3
from typing import Literal

from debit_recovery.data import queries
from debit_recovery.postcall import repository
from debit_recovery.postcall.models import CallAnalysis
from debit_recovery.postcall.validation import validate_analysis

ReviewErrorKind = Literal["not_found", "already_resolved", "invalid"]


class ReviewError(Exception):
    """The review cannot be applied; ``kind`` says what went wrong, ``issues`` why."""

    def __init__(self, kind: ReviewErrorKind, issues: list[str]) -> None:
        super().__init__("; ".join(issues))
        self.kind = kind
        self.issues = issues


def _pending(conn: sqlite3.Connection, review_id: int) -> repository.QueuedCall:
    item = repository.get_review(conn, review_id)
    if item is None:
        raise ReviewError("not_found", [f"review {review_id} does not exist."])
    if item.status != "pending":
        raise ReviewError(
            "already_resolved", [f"review {review_id} is already resolved ({item.resolution})."]
        )
    return item


def resolve_with_analysis(
    conn: sqlite3.Connection, review_id: int, analysis: CallAnalysis, reviewer: str
) -> int:
    """Save the reviewer's analysis to ``calls`` and close the review, atomically.

    Returns the new call's row ID. Raises ``ReviewError`` if the analysis is invalid,
    the member does not exist, or the call was saved in the meantime.
    """
    with conn:  # one transaction: the call is saved AND the review closed, or neither
        item = _pending(conn, review_id)
        if not queries.member_exists(conn, item.call.member_id):
            raise ReviewError(
                "invalid", [f"unknown member_id {item.call.member_id}; dismiss instead."]
            )
        issues = validate_analysis(analysis, item.call)
        if issues:
            raise ReviewError("invalid", issues)
        call_id = repository.insert_call(conn, item.call, analysis)
        if call_id is None:
            raise ReviewError(
                "already_resolved", [f"call {item.call.external_call_id} is already saved."]
            )
        repository.mark_resolved(conn, review_id, resolution="saved", resolved_by=reviewer)
    return call_id


def dismiss(conn: sqlite3.Connection, review_id: int, reviewer: str) -> None:
    """Close the review without saving anything (spam, test calls, unknown members)."""
    with conn:
        _pending(conn, review_id)
        repository.mark_resolved(conn, review_id, resolution="dismissed", resolved_by=reviewer)
