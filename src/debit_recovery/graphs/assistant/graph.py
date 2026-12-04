"""Wiring of the assistant graph.

    START -> router --consulta_estado--> data_agent <--> data_tools
                    --consulta_politica--> policy_agent -> END
                    --solicitar_accion---> action_agent -> END
                    --fuera_de_alcance---> out_of_scope -> END
    data_agent -> END when it answers without calling a tool.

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
from debit_recovery.graphs.assistant.nodes import AssistantNodes, PolicySearch
from debit_recovery.graphs.assistant.state import AssistantState, Intent
from debit_recovery.tools import DATA_TOOLS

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


def after_data_agent(state: AssistantState) -> str:
    """Loop to the tools while the agent keeps requesting tool calls."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "data_tools"
    return END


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
    builder.add_node("out_of_scope", nodes.out_of_scope)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_by_intent, INTENT_TO_NODE)
    builder.add_conditional_edges("data_agent", after_data_agent, ["data_tools", END])
    builder.add_edge("data_tools", "data_agent")
    for terminal in ("policy_agent", "action_agent", "out_of_scope"):
        builder.add_edge(terminal, END)

    return builder.compile(checkpointer=checkpointer)
