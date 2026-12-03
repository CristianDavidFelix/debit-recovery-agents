"""Tests for the LangChain data tools.

Tools that take ``ToolRuntime`` get it injected by LangGraph's ``ToolNode``, so the
tests run them the same way the agent will: a fake AI message asks for a tool call,
and a one-node graph executes it with an ``AppContext``.
"""

import json
from contextlib import closing
from pathlib import Path
from typing import Annotated, Any

import pytest
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from debit_recovery.context import AppContext
from debit_recovery.db.connection import connect
from debit_recovery.db.seed import REFERENCE_DATE
from debit_recovery.tools import DATA_TOOLS


class _State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


@pytest.fixture(scope="module")
def run_tool(seeded_db_path: Path) -> Any:
    graph = (
        StateGraph(_State, context_schema=AppContext)
        .add_node("tools", ToolNode(DATA_TOOLS))
        .add_edge(START, "tools")
        .add_edge("tools", END)
        .compile()
    )
    context = AppContext(db_path=seeded_db_path, as_of=REFERENCE_DATE)

    def _run(name: str, args: dict[str, Any]) -> ToolMessage:
        call = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call-1"}])
        result = graph.invoke({"messages": [call]}, context=context)
        message = result["messages"][-1]
        assert isinstance(message, ToolMessage)
        return message

    return _run


def test_runtime_context_is_hidden_from_the_model() -> None:
    for data_tool in DATA_TOOLS:
        schema = data_tool.tool_call_schema.model_json_schema()
        assert "runtime" not in schema["properties"], data_tool.name
        assert "member_id" in schema["properties"]
        assert data_tool.description  # the model needs a description to choose the tool


def test_get_member_status_returns_json(run_tool: Any) -> None:
    message = run_tool("get_member_status", {"member_id": "M0001"})

    payload = json.loads(message.content)
    assert payload["member_id"] == "M0001"
    assert payload["status"] in {"active", "delinquent", "closed"}


def test_member_id_is_normalized(run_tool: Any) -> None:
    message = run_tool("get_member_status", {"member_id": "  m0001 "})

    assert json.loads(message.content)["member_id"] == "M0001"


def test_get_failed_debits_uses_context_date(run_tool: Any) -> None:
    message = run_tool("get_failed_debits", {"member_id": "M0001", "months": 3})

    payload = json.loads(message.content)
    assert payload["window_end"] == REFERENCE_DATE.isoformat()
    assert payload["window_start"] == "2026-09-01"


def test_get_failed_debits_defaults_to_three_months(run_tool: Any) -> None:
    message = run_tool("get_failed_debits", {"member_id": "M0001"})

    assert json.loads(message.content)["window_start"] == "2026-09-01"


def test_member_without_calls_gets_a_clear_message(run_tool: Any, seeded_db_path: Path) -> None:
    with closing(connect(seeded_db_path, read_only=True)) as conn:
        member_id = conn.execute(
            "SELECT member_id FROM members WHERE member_id NOT IN (SELECT member_id FROM calls)"
        ).fetchone()[0]

    message = run_tool("get_last_call_outcome", {"member_id": member_id})

    assert message.content == f"Member {member_id} has no recorded calls."


def test_unknown_member_gets_a_clear_message(run_tool: Any) -> None:
    for name in ("get_member_status", "get_failed_debits", "get_last_call_outcome"):
        message = run_tool(name, {"member_id": "M9999"})
        assert message.content == "No member found with ID M9999."


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_member_status", {"member_id": "1; DROP TABLE members"}),
        ("get_member_status", {"member_id": "M42"}),
        ("get_failed_debits", {"member_id": "M0001", "months": 0}),
        ("get_failed_debits", {"member_id": "M0001", "months": 120}),
    ],
)
def test_invalid_arguments_become_error_messages(
    run_tool: Any, name: str, args: dict[str, Any]
) -> None:
    message = run_tool(name, args)

    # The graph does not crash: the model receives the validation error and can retry.
    assert message.status == "error"
