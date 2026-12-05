"""Tests for the synthetic transcripts and their labels."""

from collections import Counter
from datetime import date
from pathlib import Path

from debit_recovery.postcall.samples import (
    generate_samples,
    load_calls,
    load_expected,
    spanish_date,
    write_samples,
)

TRANSCRIPTS_DIR = Path(__file__).resolve().parents[2] / "data" / "transcripts"


def test_committed_files_match_the_generator(tmp_path: Path) -> None:
    # If this fails, run: uv run python scripts/generate_transcripts.py
    calls_path, expected_path = write_samples(tmp_path)

    assert calls_path.read_text(encoding="utf-8") == (TRANSCRIPTS_DIR / "calls.jsonl").read_text(
        encoding="utf-8"
    )
    assert expected_path.read_text(encoding="utf-8") == (
        TRANSCRIPTS_DIR / "expected.jsonl"
    ).read_text(encoding="utf-8")


def test_samples_cover_every_outcome_and_escalation() -> None:
    calls, expected = generate_samples()

    assert len(calls) == len(expected) == 24
    assert [c.external_call_id for c in calls] == [e.external_call_id for e in expected]
    assert set(Counter(e.outcome for e in expected)) == {
        "promise_to_pay",
        "refused",
        "wrong_number",
        "requested_human",
        "dropped",
        "no_answer",
    }
    assert set(e.escalation_reason for e in expected) == {
        "none",
        "requested_human",
        "disputes_debt",
        "vulnerability",
        "legal_action",
    }


def test_labels_are_consistent() -> None:
    _, expected = generate_samples()

    for label in expected:
        is_promise = label.outcome == "promise_to_pay"
        assert (label.promised_amount_usd is not None) == is_promise
        assert (label.promised_on is not None) == is_promise
        assert label.needs_human_followup == (label.escalation_reason != "none")


def test_calls_respect_contact_hours_and_use_fake_phones() -> None:
    calls = load_calls(TRANSCRIPTS_DIR / "calls.jsonl")

    for call in calls:
        assert call.started_at.weekday() != 6  # never on Sunday
        assert 9 <= call.started_at.hour < 18
    text = " ".join(turn.text for call in calls for turn in call.transcript)
    assert "0900" in text  # one call says a (fake, 0900-prefixed) phone number aloud


def test_loaders_read_the_committed_files() -> None:
    assert len(load_expected(TRANSCRIPTS_DIR / "expected.jsonl")) == 24


def test_spanish_date() -> None:
    assert spanish_date(date(2026, 12, 4)) == "el viernes 4 de diciembre"
