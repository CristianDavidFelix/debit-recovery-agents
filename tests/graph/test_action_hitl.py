"""Human-in-the-loop tests: the action agent pauses for approval and only then writes."""

from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from debit_recovery.actions.audit import AuditTrail, events_for
from debit_recovery.context import AppContext
from debit_recovery.db.connection import connect
from debit_recovery.db.seed import REFERENCE_DATE
from debit_recovery.graphs.assistant import build_assistant_graph, prompts
from debit_recovery.graphs.assistant.state import AssistantState
from debit_recovery.llm import DemoChatModel
from debit_recovery.rag import RetrievedChunk
from debit_recovery.tools import ACTION_TOOLS

APPROVE = {"decision": "approve", "reviewer": "ana.perez", "role": "operator"}


class _NoPolicies:
    def search(self, query: str) -> list[RetrievedChunk]:
        return []


@pytest.fixture
def context(writable_db_path: Path) -> AppContext:
    return AppContext(db_path=writable_db_path, as_of=REFERENCE_DATE)


@pytest.fixture
def graph() -> Any:
    return build_assistant_graph(DemoChatModel(), _NoPolicies(), checkpointer=InMemorySaver())


def run(graph: Any, value: Any, context: AppContext, thread_id: str = "t1") -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    result: dict[str, Any] = graph.invoke(value, config, context=context)
    return result


def ask(graph: Any, text: str, context: AppContext, thread_id: str = "t1") -> dict[str, Any]:
    return run(graph, {"messages": [HumanMessage(text)]}, context, thread_id)


def count_rows(context: AppContext, table: str) -> int:
    with closing(connect(context.db_path, read_only=True)) as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # noqa: S608


def test_action_request_pauses_with_the_exact_plan(graph: Any, context: AppContext) -> None:
    result = ask(graph, "Programa un reintento del débito de M0008", context)

    request = result["__interrupt__"][0].value
    assert request["type"] == "action_approval"
    assert request["action"] == "schedule_debit_retry"
    assert request["plan"]["scheduled_for"] == "2026-12-07"
    assert "230.00 USD el 2026-12-07" in request["summary"]
    assert count_rows(context, "debit_retries") == 0  # nothing written while waiting


def test_approval_executes_the_action(graph: Any, context: AppContext) -> None:
    ask(graph, "Programa un reintento del débito de M0008", context)

    result = run(graph, Command(resume=APPROVE), context)

    assert "__interrupt__" not in result
    assert count_rows(context, "debit_retries") == 1
    assert "Aprobado por operator:ana.perez" in result["messages"][-1].text


def test_rejection_writes_nothing(graph: Any, context: AppContext) -> None:
    before = count_rows(context, "payment_agreements")
    ask(graph, "Crea un acuerdo de pago de 4 cuotas para M0018", context)

    result = run(
        graph,
        Command(resume={"decision": "reject", "reviewer": "luis", "reason": "No aceptó"}),
        context,
    )

    assert count_rows(context, "payment_agreements") == before
    assert result["messages"][-1].text.startswith("La acción fue rechazada por luis")
    # The model's tool call is answered, so the conversation stays valid for chat APIs.
    assert isinstance(result["messages"][-2], ToolMessage)


def test_policy_violation_is_explained_without_asking_anyone(
    graph: Any, context: AppContext
) -> None:
    result = ask(graph, "Crea un acuerdo de pago para M0001", context)

    assert "__interrupt__" not in result
    assert "acuerdo de pago activo" in result["messages"][-1].text


def test_invalid_review_answer_asks_again(graph: Any, context: AppContext) -> None:
    ask(graph, "Programa un reintento del débito de M0008", context)

    result = run(graph, Command(resume="sí, dale"), context)

    request = result["__interrupt__"][0].value
    assert request["error"].startswith("Invalid response")
    assert count_rows(context, "debit_retries") == 0

    run(graph, Command(resume=APPROVE), context)  # a valid answer still works
    assert count_rows(context, "debit_retries") == 1


def test_supervisor_action_cannot_be_approved_by_an_operator(
    graph: Any, context: AppContext
) -> None:
    with closing(connect(context.db_path)) as conn, conn:
        conn.execute("UPDATE debits SET amount_cents = 600_00 WHERE member_id = 'M0008'")
    ask(graph, "Programa un reintento del débito de M0008", context)

    result = run(graph, Command(resume=APPROVE), context)

    assert result["messages"][-1].text == prompts.SUPERVISOR_REQUIRED_REPLY
    assert count_rows(context, "debit_retries") == 0


def test_supervisor_can_approve_a_supervisor_action(graph: Any, context: AppContext) -> None:
    with closing(connect(context.db_path)) as conn, conn:
        conn.execute("UPDATE debits SET amount_cents = 600_00 WHERE member_id = 'M0008'")
    ask(graph, "Programa un reintento del débito de M0008", context)

    run(graph, Command(resume={**APPROVE, "role": "supervisor"}), context)

    assert count_rows(context, "debit_retries") == 1


def test_data_changed_while_waiting_blocks_execution(graph: Any, context: AppContext) -> None:
    ask(graph, "Crea un acuerdo de pago para M0008", context)
    # While the request waits, another operator signs an agreement with the member.
    with closing(connect(context.db_path)) as conn, conn:
        conn.execute(
            """
            INSERT INTO payment_agreements (member_id, created_at, total_amount_cents,
                                            installments, first_due_on, status, approved_by)
            VALUES ('M0008', '2026-11-30', 46000, 2, '2026-12-15', 'active', 'operator:x')
            """
        )

    result = run(graph, Command(resume=APPROVE), context)

    assert result["messages"][-1].text.startswith("No se ejecutó la acción")
    assert count_rows(context, "payment_agreements") == 11  # 10 seeded + the other operator's


def test_missing_member_id_is_asked_for(graph: Any, context: AppContext) -> None:
    result = ask(graph, "Programa un reintento del débito", context)

    assert "__interrupt__" not in result
    assert "ID del socio" in result["messages"][-1].text


class _TwoActionsModel(DemoChatModel):
    """Requests two actions at once."""

    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        if "schedule_debit_retry" not in self.bound_tool_names:
            return super()._respond(messages)
        calls = [
            {"name": "schedule_debit_retry", "args": {"member_id": "M0008"}, "id": "a"},
            {"name": "schedule_debit_retry", "args": {"member_id": "M0058"}, "id": "b"},
        ]
        return AIMessage("", tool_calls=calls)


def test_two_actions_at_once_are_refused(context: AppContext) -> None:
    graph = build_assistant_graph(_TwoActionsModel(), _NoPolicies(), checkpointer=InMemorySaver())

    result = ask(graph, "Programa reintentos para M0008 y M0058", context)

    assert result["messages"][-1].text == prompts.ONE_ACTION_REPLY
    assert [m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)] == ["a", "b"]


def test_action_tool_refuses_to_run_without_approval(context: AppContext) -> None:
    # Defence in depth: wire the tool node WITHOUT the review and call it directly.
    builder = StateGraph(AssistantState, context_schema=AppContext)
    builder.add_node("tools", ToolNode(ACTION_TOOLS))
    builder.add_edge(START, "tools")
    call = {"name": "schedule_debit_retry", "args": {"member_id": "M0008"}, "id": "x"}

    result = builder.compile().invoke(
        {"messages": [AIMessage("", tool_calls=[call])]}, context=context
    )

    assert result["messages"][-1].text.startswith("Refused")
    assert count_rows(context, "debit_retries") == 0


class _BadArgsModel(DemoChatModel):
    """Requests an action with an invalid member ID."""

    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        if "schedule_debit_retry" not in self.bound_tool_names:
            return super()._respond(messages)
        call = {"name": "schedule_debit_retry", "args": {"member_id": "socio 8"}, "id": "x"}
        return AIMessage("", tool_calls=[call])


def test_invalid_action_arguments_are_refused(context: AppContext) -> None:
    graph = build_assistant_graph(_BadArgsModel(), _NoPolicies(), checkpointer=InMemorySaver())

    result = ask(graph, "Programa un reintento para M0008", context)

    assert result["messages"][-1].text == prompts.INVALID_ACTION_REPLY
    assert "__interrupt__" not in result


def audit_events(context: AppContext, thread_id: str = "t1") -> list[str]:
    with closing(connect(context.db_path, read_only=True)) as conn:
        rows = conn.execute(
            "SELECT tool_call_id FROM action_audit WHERE thread_id = ? LIMIT 1", (thread_id,)
        ).fetchone()
        if rows is None:
            return []
        return [e.event for e in events_for(conn, AuditTrail(thread_id, rows[0]))]


def test_audit_trail_of_an_approved_action(graph: Any, context: AppContext) -> None:
    ask(graph, "Programa un reintento del débito de M0008", context)
    assert audit_events(context) == ["requested"]

    run(graph, Command(resume=APPROVE), context)

    assert audit_events(context) == ["requested", "approved", "executed"]


def test_audit_trail_of_a_rejected_action(graph: Any, context: AppContext) -> None:
    ask(graph, "Programa un reintento del débito de M0008", context)
    run(graph, Command(resume="mal formato"), context)  # invalid answers are not decisions
    run(graph, Command(resume={**APPROVE, "decision": "reject"}), context)

    assert audit_events(context) == ["requested", "rejected"]


def test_audit_trail_of_a_blocked_action(graph: Any, context: AppContext) -> None:
    ask(graph, "Crea un acuerdo de pago para M0001", context)

    assert audit_events(context) == ["blocked"]
