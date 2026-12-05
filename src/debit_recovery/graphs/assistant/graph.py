"""Wiring of the assistant graph.

    START -> router --consulta_estado--> data_agent <--> data_tools
                    --consulta_politica--> policy_agent -> END
                    --solicitar_accion---> action_agent -> prepare_action -> human_review
                                                ^                                 |
                                                +----------- action_tools <-------+
                    --fuera_de_alcance---> out_of_scope -> END
    data_agent / action_agent -> END when they answer without calling a tool.
    prepare_action / human_review -> END when the policy blocks it or a person rejects it
    (they route with ``Command(goto=...)``; see hitl.py). ``human_review`` pauses the
    graph with ``interrupt()``, so action requests need a checkpointer.

The LLM and the policy search are parameters (dependency injection): tests and the
demo pass ``DemoChatModel``; production passes Gemini or OpenAI. The graph never
reads settings or opens indexes itself: ``debit_recovery.bootstrap`` assembles it.
"""

from collections.abc import Hashable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from debit_recovery.context import AppContext
from debit_recovery.graphs.assistant.hitl import human_review, prepare_action
from debit_recovery.graphs.assistant.nodes import AssistantNodes, PolicySearch
from debit_recovery.graphs.assistant.state import AssistantState, Intent
from debit_recovery.tools import ACTION_TOOLS, DATA_TOOLS

# Keys are the Intent values (a test checks none is missing). The annotation matches
# what add_conditional_edges declares: any hashable key -> node name.
INTENT_TO_NODE: dict[Hashable, str] = {
    "consulta_estado": "data_agent",
    "consulta_politica": "policy_agent",
    "solicitar_accion": "action_agent",
    "fuera_de_alcance": "out_of_scope",
}


def route_by_intent(state: AssistantState) -> Intent:
    return state["intent"]


def _requests_tools(state: AssistantState) -> bool:
    last = state["messages"][-1]
    return isinstance(last, AIMessage) and bool(last.tool_calls)


def after_data_agent(state: AssistantState) -> str:
    """Loop to the tools while the agent keeps requesting tool calls."""
    return "data_tools" if _requests_tools(state) else END


def after_action_agent(state: AssistantState) -> str:
    """An action request never goes straight to the tools: it is reviewed first."""
    return "prepare_action" if _requests_tools(state) else END


def build_assistant_graph(
    llm: BaseChatModel,
    policy_search: PolicySearch,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AssistantState, AppContext, AssistantState, AssistantState]:
    nodes = AssistantNodes(llm, policy_search)
    builder = StateGraph(AssistantState, context_schema=AppContext)

    builder.add_node("router", nodes.router)
    builder.add_node("data_agent", nodes.data_agent)
    builder.add_node("data_tools", ToolNode(DATA_TOOLS))
    builder.add_node("policy_agent", nodes.policy_agent)
    builder.add_node("action_agent", nodes.action_agent)
    builder.add_node("prepare_action", prepare_action)
    builder.add_node("human_review", human_review)
    builder.add_node("action_tools", ToolNode(ACTION_TOOLS))
    builder.add_node("out_of_scope", nodes.out_of_scope)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_by_intent, INTENT_TO_NODE)
    builder.add_conditional_edges("data_agent", after_data_agent, ["data_tools", END])
    builder.add_edge("data_tools", "data_agent")
    builder.add_conditional_edges("action_agent", after_action_agent, ["prepare_action", END])
    builder.add_edge("action_tools", "action_agent")
    for terminal in ("policy_agent", "out_of_scope"):
        builder.add_edge(terminal, END)

    return builder.compile(checkpointer=checkpointer)
