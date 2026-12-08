"""Tests of the UI's SSE parser and display helpers."""

from debit_recovery.ui.format import error_text, safe_markdown, step_label
from debit_recovery.ui.sse import SseEvent, parse_sse


def test_events_are_parsed_with_json_data() -> None:
    lines = ["event: thread", 'data: {"thread_id": "t1"}', "", "event: answer", 'data: "hola"', ""]

    assert list(parse_sse(lines)) == [
        SseEvent("thread", {"thread_id": "t1"}),
        SseEvent("answer", "hola"),
    ]


def test_keep_alive_comments_crlf_and_multiline_data() -> None:
    lines = [": ping\r", "event: step\r", "data: [1,\r", "data: 2]\r", "\r", ": ping"]

    assert list(parse_sse(lines)) == [SseEvent("step", [1, 2])]


def test_event_without_trailing_blank_line_and_default_name() -> None:
    assert list(parse_sse(['data: {"a": 1}'])) == [SseEvent("message", {"a": 1})]


def test_step_label_names_intent_and_tools() -> None:
    assert step_label({"node": "router", "intent": "consulta_estado", "tool_calls": []}) == (
        "Clasificando la consulta → consulta de estado"
    )
    assert step_label(
        {"node": "data_agent", "intent": None, "tool_calls": ["get_member_status"]}
    ) == ("Consultando los datos del socio: `get_member_status`")
    assert step_label({"node": "new_node"}) == "new_node"  # unknown nodes still show


def test_error_text_reads_fastapi_validation_errors() -> None:
    detail = [{"loc": ["body", "reviewer"], "msg": "String should match pattern"}]

    assert error_text(detail) == "reviewer: String should match pattern"
    assert error_text("Thread busy") == "Thread busy"


def test_dollar_signs_are_not_latex() -> None:
    assert safe_markdown("de $20 a $30") == "de \\$20 a \\$30"
