"""Tests of the batch processor (demo model, no network)."""

from pathlib import Path
from typing import Any

import pytest

from debit_recovery.context import AppContext
from debit_recovery.db.seed import REFERENCE_DATE
from debit_recovery.llm import DemoChatModel
from debit_recovery.postcall.graph import build_postcall_graph
from debit_recovery.postcall.processor import PostCallProcessor
from debit_recovery.postcall.samples import load_calls

CALLS = load_calls(Path(__file__).resolve().parents[2] / "data/transcripts/calls.jsonl")


@pytest.fixture
def processor(writable_db_path: Path) -> PostCallProcessor:
    context = AppContext(db_path=writable_db_path, as_of=REFERENCE_DATE)
    return PostCallProcessor(build_postcall_graph(DemoChatModel()), context)


def test_batch_reports_every_call_and_counts(processor: PostCallProcessor) -> None:
    unknown = CALLS[1].model_copy(update={"external_call_id": "call-x", "member_id": "M9999"})
    seen: list[str] = []

    summary = processor.process_batch(
        [CALLS[0], CALLS[0], unknown], on_result=lambda r: seen.append(r.status)
    )

    assert seen == ["saved", "duplicate", "queued_for_review"]
    assert summary.counts == {"saved": 1, "duplicate": 1, "queued_for_review": 1}
    assert summary.llm_calls == 1  # neither the duplicate nor the unknown member used it
    assert summary.results[0].call_id is not None
    assert summary.results[2].review_id is not None


def test_one_failing_call_does_not_stop_the_batch(
    processor: PostCallProcessor, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = processor.process

    def flaky(call: Any) -> Any:
        if call.external_call_id == CALLS[1].external_call_id:
            raise TimeoutError("provider timed out")
        return original(call)

    monkeypatch.setattr(processor, "process", flaky)

    summary = processor.process_batch(CALLS[:3])

    assert [r.status for r in summary.results] == ["saved", "error", "saved"]
    assert summary.results[1].error == "TimeoutError: provider timed out"


def test_processing_the_file_again_spends_no_tokens(processor: PostCallProcessor) -> None:
    processor.process_batch(CALLS)

    again = processor.process_batch(CALLS)

    assert again.counts == {"duplicate": len(CALLS)}
    assert again.llm_calls == 0
