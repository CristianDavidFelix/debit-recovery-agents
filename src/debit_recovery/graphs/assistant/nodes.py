"""Nodes of the assistant graph.

A node is a plain function (here, a method): it receives the current state and
returns a dict with the keys it wants to update.

Router vs. supervisor (see docs/adr/0002-router-over-supervisor.md):
a *supervisor* is an LLM that runs in a loop, delegates to an agent, reads the
result, and decides again, possibly calling several agents per turn. A *router*
classifies once and hands the turn to exactly one agent. This assistant's intents
are disjoint (a question is about data, OR policy, OR an action), so a router is
enough, and it is cheaper (one classification call), faster, and easier to test
and evaluate: "was the intent right?" is a single, measurable label.
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from debit_recovery.context import AppContext
from debit_recovery.graphs.assistant import prompts
from debit_recovery.graphs.assistant.state import AssistantState, RouteDecision
from debit_recovery.tools import DATA_TOOLS

# Max tool-calling rounds per user turn. Normal questions need 1-2; anything beyond
# this is the model looping, which costs tokens and never converges.
MAX_TOOL_ROUNDS = 4
# The router only needs recent context to resolve references ("¿y sus llamadas?").
ROUTER_HISTORY = 6


def _conversation_only(messages: list[AnyMessage]) -> list[AnyMessage]:
    """User messages and final AI answers, without tool-call plumbing."""
    return [
        m
        for m in messages
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)
    ]


class AssistantNodes:
    """Holds the model-derived runnables so they are built once per graph, not per call."""

    def __init__(self, llm: BaseChatModel) -> None:
        self._router_llm = llm.with_structured_output(RouteDecision)
        self._data_llm = llm.bind_tools(DATA_TOOLS)

    def router(self, state: AssistantState) -> dict[str, Any]:
        history = _conversation_only(state["messages"])[-ROUTER_HISTORY:]
        decision = self._router_llm.invoke([SystemMessage(prompts.ROUTER_PROMPT), *history])
        if not isinstance(decision, RouteDecision):  # narrows the type for mypy, too
            raise TypeError(f"Router returned {type(decision).__name__}, not RouteDecision")
        # A new user turn starts here, so the loop counter resets.
        return {"intent": decision.intent, "tool_rounds": 0}

    def data_agent(self, state: AssistantState, runtime: Runtime[AppContext]) -> dict[str, Any]:
        rounds = state.get("tool_rounds", 0)
        if rounds >= MAX_TOOL_ROUNDS:
            return {"messages": [AIMessage(prompts.LOOP_LIMIT_REPLY)]}

        system = SystemMessage(prompts.DATA_AGENT_PROMPT.format(as_of=runtime.context.as_of))
        response = self._data_llm.invoke([system, *state["messages"]])
        update: dict[str, Any] = {"messages": [response]}
        if isinstance(response, AIMessage) and response.tool_calls:
            update["tool_rounds"] = rounds + 1
        return update

    @staticmethod
    def policy_agent(state: AssistantState) -> dict[str, Any]:
        return {"messages": [AIMessage(prompts.POLICY_AGENT_PLACEHOLDER)]}

    @staticmethod
    def action_agent(state: AssistantState) -> dict[str, Any]:
        return {"messages": [AIMessage(prompts.ACTION_AGENT_PLACEHOLDER)]}

    @staticmethod
    def out_of_scope(state: AssistantState) -> dict[str, Any]:
        # A fixed reply, no LLM call: nothing to hallucinate, nothing to jailbreak.
        return {"messages": [AIMessage(prompts.OUT_OF_SCOPE_REPLY)]}
