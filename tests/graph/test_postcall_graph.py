"""Tests of the post-call pipeline graph (demo model, no network)."""

import json
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from debit_recovery.context import AppContext
from debit_recovery.db.connection import connect
from debit_recovery.db.seed import REFERENCE_DATE
from debit_recovery.llm import DemoChatModel
from debit_recovery.llm.demo_postcall import call_analysis
from debit_recovery.postcall.graph import MAX_EXTRACTION_ATTEMPTS, build_postcall_graph
from debit_recovery.postcall.models import CallAnalysis, CallRecord
from debit_recovery.postcall.samples import load_calls, load_expected

TRANSCRIPTS = Path(__file__).resolve().parents[2] / "data" / "transcripts"
CALLS = {c.external_call_id: c for c in load_calls(TRANSCRIPTS / "calls.jsonl")}
EXPECTED = {e.external_call_id: e for e in load_expected(TRANSCRIPTS / "expected.jsonl")}


@pytest.fixture
def context(writable_db_path: Path) -> AppContext:
    return AppContext(db_path=writable_db_path, as_of=REFERENCE_DATE)


def process(llm: Any, call: CallRecord, context: AppContext) -> dict[str, Any]:
    result: dict[str, Any] = build_postcall_graph(llm).invoke({"call": call}, context=context)
    return result


def saved_call(context: AppContext, external_call_id: str) -> Any:
    with closing(connect(context.db_path, read_only=True)) as conn:
        return conn.execute(
            "SELECT * FROM calls WHERE external_call_id = ?", (external_call_id,)
        ).fetchone()


def queue(context: AppContext) -> list[Any]:
    with closing(connect(context.db_path, read_only=True)) as conn:
        return conn.execute("SELECT * FROM postcall_review_queue").fetchall()


class _ScriptedModel(DemoChatModel):
    """Answers CallAnalysis with ``script(messages, attempt)`` and records every input."""

    script: Callable[[list[BaseMessage], int], dict[str, Any]] = lambda m, _: call_analysis(m)
    inputs: list[list[BaseMessage]] = Field(default_factory=list)

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> Any:  # type: ignore[override]
        def run(messages: list[BaseMessage]) -> CallAnalysis:
            self.inputs.append(messages)
            return CallAnalysis.model_validate(self.script(messages, len(self.inputs)))

        return RunnableLambda(run)


# ----------------------------------------------------------------------------- happy path
@pytest.mark.parametrize("call_id", ["call-0001", "call-0007", "call-0018", "call-0024"])
def test_call_is_analysed_and_saved(call_id: str, context: AppContext) -> None:
    result = process(DemoChatModel(), CALLS[call_id], context)

    assert result["status"] == "saved"
    row = saved_call(context, call_id)
    expected = EXPECTED[call_id]
    assert row["outcome"] == expected.outcome
    assert row["needs_human_followup"] == int(expected.needs_human_followup)
    if expected.promised_amount_usd is not None:
        assert row["promised_amount_cents"] == int(expected.promised_amount_usd * 100)
        assert row["promised_on"] == str(expected.promised_on)
    assert row["summary"]
    assert row["debit_id"] is not None  # linked to the member's latest failed debit


def test_model_never_sees_the_phone_number(context: AppContext) -> None:
    model = _ScriptedModel(inputs=[])
    call = CALLS["call-0009"]  # the member says a phone number aloud
    phone = next(w for t in call.transcript for w in t.text.split() if w.startswith("0900"))

    process(model, call, context)

    sent = " ".join(m.text for m in model.inputs[0])
    assert phone.rstrip(",") not in sent
    assert "[PHONE ***" in sent
    assert phone.rstrip(",") not in saved_call(context, "call-0009")["summary"]


# ----------------------------------------------------------------------------- idempotency
def test_same_call_twice_is_saved_once_without_a_second_llm_call(context: AppContext) -> None:
    model = _ScriptedModel(inputs=[])
    process(model, CALLS["call-0001"], context)

    result = process(model, CALLS["call-0001"], context)

    assert result["status"] == "duplicate"
    assert len(model.inputs) == 1  # the duplicate was caught before extraction


def test_concurrent_duplicate_is_ignored_on_insert(context: AppContext) -> None:
    call = CALLS["call-0001"]

    def save_first(messages: list[BaseMessage], attempt: int) -> dict[str, Any]:
        # Another worker saves the same call while this one is extracting.
        with closing(connect(context.db_path)) as conn, conn:
            conn.execute(
                "INSERT INTO calls (external_call_id, member_id, started_at, duration_seconds,"
                " outcome) VALUES (?, ?, '2026-11-23T11:44', 1, 'dropped')",
                (call.external_call_id, call.member_id),
            )
        return call_analysis(messages)

    result = process(_ScriptedModel(inputs=[], script=save_first), call, context)

    assert result["status"] == "duplicate"
    assert saved_call(context, call.external_call_id)["outcome"] == "dropped"


# ----------------------------------------------------------------------------- retry / review
def test_invalid_extraction_is_retried_with_the_issues_as_feedback(context: AppContext) -> None:
    def wrong_then_right(messages: list[BaseMessage], attempt: int) -> dict[str, Any]:
        good = call_analysis(messages)
        if attempt == 1:  # first answer: the agent's amount, not the member's
            return {**good, "promised_amount_usd": "999.00"}
        return good

    model = _ScriptedModel(inputs=[], script=wrong_then_right)
    result = process(model, CALLS["call-0007"], context)

    assert (result["status"], result["attempts"]) == ("saved", 2)
    feedback = model.inputs[1][-1].text
    assert "999.00 is not an amount the member said" in feedback


def test_extraction_still_invalid_after_retries_goes_to_review(context: AppContext) -> None:
    def always_wrong(messages: list[BaseMessage], attempt: int) -> dict[str, Any]:
        return {**call_analysis(messages), "summary": "Llamar al 0991234567."}

    model = _ScriptedModel(inputs=[], script=always_wrong)
    result = process(model, CALLS["call-0001"], context)

    assert result["status"] == "queued_for_review"
    assert len(model.inputs) == MAX_EXTRACTION_ATTEMPTS
    assert saved_call(context, "call-0001") is None  # invalid data never reaches `calls`
    [item] = queue(context)
    assert item["reason"] == "validation_failed"
    assert "personal data" in json.loads(item["issues"])[0]
    assert json.loads(item["analysis"])["outcome"] == "promise_to_pay"


def test_unknown_member_goes_to_review_without_calling_the_model(context: AppContext) -> None:
    model = _ScriptedModel(inputs=[])
    call = CALLS["call-0001"].model_copy(update={"member_id": "M9999"})

    result = process(model, call, context)

    assert result["status"] == "queued_for_review"
    assert model.inputs == []
    [item] = queue(context)
    assert (item["reason"], item["analysis"]) == ("invalid_input", None)


def test_queued_call_stores_the_transcript_masked(context: AppContext) -> None:
    call = CALLS["call-0009"].model_copy(update={"member_id": "M9999"})  # says a phone
    phone = next(w for t in call.transcript for w in t.text.split() if w.startswith("0900"))

    process(DemoChatModel(), call, context)

    [item] = queue(context)
    assert phone.rstrip(",") not in item["call"]
    assert "[PHONE ***" in item["call"]


def test_call_delivered_again_while_in_review_is_a_duplicate(context: AppContext) -> None:
    call = CALLS["call-0001"].model_copy(update={"member_id": "M9999"})
    process(DemoChatModel(), call, context)

    result = process(DemoChatModel(), call, context)

    assert result["status"] == "duplicate"
    assert len(queue(context)) == 1


def test_empty_transcript_goes_to_review(context: AppContext) -> None:
    call = CALLS["call-0001"].model_copy(update={"transcript": []})

    assert process(DemoChatModel(), call, context)["status"] == "queued_for_review"


def test_graph_can_be_drawn() -> None:
    mermaid = build_postcall_graph(DemoChatModel()).get_graph().draw_mermaid()

    for node in ("prepare", "extract", "validate", "save", "queue_for_review"):
        assert node in mermaid
