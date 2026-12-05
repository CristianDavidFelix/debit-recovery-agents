"""Tests of the review queue: repository functions and human resolution."""

from collections.abc import Iterator
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from debit_recovery.db.connection import connect
from debit_recovery.postcall import repository
from debit_recovery.postcall.models import CallAnalysis, CallRecord
from debit_recovery.postcall.review import ReviewError, dismiss, resolve_with_analysis
from debit_recovery.postcall.samples import load_calls, load_expected

CALLS = {
    c.external_call_id: c
    for c in load_calls(Path(__file__).resolve().parents[2] / "data/transcripts/calls.jsonl")
}


@pytest.fixture
def conn(writable_db_path: Path) -> Iterator[Any]:
    with closing(connect(writable_db_path)) as connection:
        yield connection


def queue_call(conn: Any, call: CallRecord) -> int:
    with conn:
        review_id = repository.enqueue(
            conn, call, reason="validation_failed", issues=["bad amount"], analysis=None
        )
    assert review_id is not None
    return review_id


@pytest.fixture
def correct_analysis() -> CallAnalysis:
    path = Path(__file__).resolve().parents[2] / "data/transcripts/expected.jsonl"
    expected = next(e for e in load_expected(path) if e.external_call_id == "call-0001")
    return CallAnalysis(
        summary="El socio se comprometió a pagar.",
        **expected.model_dump(exclude={"external_call_id"}),
    )


# ----------------------------------------------------------------------------- repository
def test_already_received_covers_saved_pending_and_dismissed(conn: Any) -> None:
    call = CALLS["call-0001"]
    assert not repository.already_received(conn, call.external_call_id)

    review_id = queue_call(conn, call)
    assert repository.already_received(conn, call.external_call_id)

    with conn:
        dismiss(conn, review_id, "ana.perez")
    assert repository.already_received(conn, call.external_call_id)


def test_a_call_is_queued_only_once(conn: Any) -> None:
    queue_call(conn, CALLS["call-0001"])
    with conn:
        again = repository.enqueue(
            conn, CALLS["call-0001"], reason="invalid_input", issues=[], analysis=None
        )
    assert again is None
    assert len(repository.pending_reviews(conn)) == 1


def test_masked_call_hides_personal_data_but_keeps_the_rest() -> None:
    call = CALLS["call-0009"]
    masked = repository.masked_call(call)

    assert "[PHONE ***" in masked.transcript_text()
    assert masked.model_dump(exclude={"transcript"}) == call.model_dump(exclude={"transcript"})
    assert len(masked.transcript) == len(call.transcript)


def test_mark_resolved_closes_a_pending_review_once(conn: Any) -> None:
    review_id = queue_call(conn, CALLS["call-0001"])

    assert repository.mark_resolved(conn, review_id, resolution="dismissed", resolved_by="ana")
    assert not repository.mark_resolved(conn, review_id, resolution="saved", resolved_by="ana")
    item = repository.get_review(conn, review_id)
    assert item is not None
    assert (item.status, item.resolution, item.resolved_by) == ("resolved", "dismissed", "ana")


# ----------------------------------------------------------------------------- resolution
def test_resolve_saves_the_call_and_closes_the_review(
    conn: Any, correct_analysis: CallAnalysis
) -> None:
    review_id = queue_call(conn, CALLS["call-0001"])

    call_id = resolve_with_analysis(conn, review_id, correct_analysis, "ana.perez")

    row = conn.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
    assert (row["external_call_id"], row["outcome"]) == ("call-0001", "promise_to_pay")
    item = repository.get_review(conn, review_id)
    assert item is not None
    assert (item.resolution, item.resolved_by) == ("saved", "ana.perez")
    assert repository.pending_reviews(conn) == []


def test_invalid_human_analysis_is_rejected_and_nothing_changes(
    conn: Any, correct_analysis: CallAnalysis
) -> None:
    review_id = queue_call(conn, CALLS["call-0001"])
    typo = correct_analysis.model_copy(update={"promised_amount_usd": Decimal("850.00")})

    with pytest.raises(ReviewError, match=r"850.00 is not an amount the member said"):
        resolve_with_analysis(conn, review_id, typo, "ana.perez")

    assert (
        conn.execute("SELECT 1 FROM calls WHERE external_call_id = 'call-0001'").fetchone() is None
    )
    assert len(repository.pending_reviews(conn)) == 1


def test_unknown_member_cannot_be_saved(conn: Any, correct_analysis: CallAnalysis) -> None:
    review_id = queue_call(conn, CALLS["call-0001"].model_copy(update={"member_id": "M9999"}))

    with pytest.raises(ReviewError, match="unknown member_id"):
        resolve_with_analysis(conn, review_id, correct_analysis, "ana.perez")


def test_resolved_or_missing_review_cannot_be_resolved_again(
    conn: Any, correct_analysis: CallAnalysis
) -> None:
    review_id = queue_call(conn, CALLS["call-0001"])
    dismiss(conn, review_id, "ana.perez")

    with pytest.raises(ReviewError, match="already resolved"):
        resolve_with_analysis(conn, review_id, correct_analysis, "ana.perez")
    with pytest.raises(ReviewError, match="does not exist"):
        dismiss(conn, 999, "ana.perez")
