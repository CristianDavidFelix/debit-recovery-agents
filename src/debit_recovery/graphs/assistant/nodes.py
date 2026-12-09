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

from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.runnables import Runnable
from langgraph.runtime import Runtime

from debit_recovery.context import AppContext
from debit_recovery.graphs.assistant import prompts
from debit_recovery.graphs.assistant.policy_rag import (
    format_policy_context,
    grounded_citations,
    render_answer,
)
from debit_recovery.graphs.assistant.state import AssistantState, PolicyAnswer, RouteDecision
from debit_recovery.rag import RetrievedChunk
from debit_recovery.tools import ACTION_TOOLS, DATA_TOOLS

# Max tool-calling rounds per user turn. Normal questions need 1-2; anything beyond
# this is the model looping, which costs tokens and never converges.
MAX_TOOL_ROUNDS = 4
# Router and policy agent only need recent context to resolve references
# ("¿y sus llamadas?"); a short window also keeps token usage flat in long chats.
HISTORY_WINDOW = 6


class PolicySearch(Protocol):
    """What the policy agent needs from a retriever (``PolicyRetriever`` satisfies it).

    The node depends on this small interface, not on Chroma: tests pass a fake, and
    swapping the vector store does not touch the graph.
    """

    def search(self, query: str) -> list[RetrievedChunk]: ...


def _conversation_only(messages: list[AnyMessage]) -> list[AnyMessage]:
    """User messages and final AI answers, without tool-call plumbing."""
    return [
        m
        for m in messages
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)
    ]


def _latest_question(messages: list[AnyMessage]) -> str:
    # str(): ``.text`` is a str subclass (TextAccessor) that the Gemini embeddings API
    # rejects with 500 INTERNAL. Found by the first eval run with the real model.
    return next((str(m.text) for m in reversed(messages) if isinstance(m, HumanMessage)), "")


def _tool_agent_step(
    state: AssistantState, llm: Runnable[LanguageModelInput, BaseMessage], system_prompt: str
) -> dict[str, Any]:
    """One step of a tool-calling agent, with the per-turn loop guard."""
    rounds = state.get("tool_rounds", 0)
    if rounds >= MAX_TOOL_ROUNDS:
        return {"messages": [AIMessage(prompts.LOOP_LIMIT_REPLY)]}

    response = llm.invoke([SystemMessage(system_prompt), *state["messages"]])
    update: dict[str, Any] = {"messages": [response]}
    if isinstance(response, AIMessage) and response.tool_calls:
        update["tool_rounds"] = rounds + 1
    return update


class AssistantNodes:
    """Holds the dependencies and model-derived runnables, built once per graph."""

    def __init__(self, llm: BaseChatModel, policy_search: PolicySearch) -> None:
        self._router_llm = llm.with_structured_output(RouteDecision)
        self._data_llm = llm.bind_tools(DATA_TOOLS)
        self._action_llm = llm.bind_tools(ACTION_TOOLS)
        self._policy_llm = llm.with_structured_output(PolicyAnswer)
        self._policy_search = policy_search

    def router(self, state: AssistantState) -> dict[str, Any]:
        history = _conversation_only(state["messages"])[-HISTORY_WINDOW:]
        decision = self._router_llm.invoke([SystemMessage(prompts.ROUTER_PROMPT), *history])
        if not isinstance(decision, RouteDecision):  # narrows the type for mypy, too
            raise TypeError(f"Router returned {type(decision).__name__}, not RouteDecision")
        # A new user turn starts here: reset the per-turn fields.
        return {
            "intent": decision.intent,
            "tool_rounds": 0,
            "citations": [],
            "pending_action": None,
            "approval": None,
        }

    def data_agent(self, state: AssistantState, runtime: Runtime[AppContext]) -> dict[str, Any]:
        prompt = prompts.DATA_AGENT_PROMPT.format(as_of=runtime.context.as_of)
        return _tool_agent_step(state, self._data_llm, prompt)

    def action_agent(self, state: AssistantState, runtime: Runtime[AppContext]) -> dict[str, Any]:
        """Turns a request into ONE action tool call (or asks for what is missing), and
        after the tool ran, tells the user what happened. It never executes anything:
        the call goes to prepare_action and human_review first (see hitl.py)."""
        prompt = prompts.ACTION_AGENT_PROMPT.format(as_of=runtime.context.as_of)
        return _tool_agent_step(state, self._action_llm, prompt)

    def policy_agent(self, state: AssistantState) -> dict[str, Any]:
        """Retrieve, then answer from the excerpts only (a fixed 2-step RAG chain).

        Not a tool-calling agent: every policy question needs exactly one search, so
        letting the model decide whether to search would only add a call and a way to
        skip retrieval. See docs/adr/0005-policy-rag-as-a-fixed-chain.md.
        """
        not_found = {"messages": [AIMessage(prompts.POLICY_NOT_FOUND_REPLY)], "citations": []}

        chunks = self._policy_search.search(_latest_question(state["messages"]))
        if not chunks:
            return not_found  # nothing relevant: no LLM call, nothing to hallucinate

        system = SystemMessage(
            prompts.POLICY_AGENT_PROMPT.format(context=format_policy_context(chunks))
        )
        history = _conversation_only(state["messages"])[-HISTORY_WINDOW:]
        result = self._policy_llm.invoke([system, *history])
        if not isinstance(result, PolicyAnswer):
            raise TypeError(f"Policy agent returned {type(result).__name__}, not PolicyAnswer")

        citations = grounded_citations(result.citations, chunks)
        if not (result.answerable and result.answer.strip() and citations):
            return not_found
        return {
            "messages": [AIMessage(render_answer(result.answer, citations))],
            "citations": citations,
        }

    @staticmethod
    def out_of_scope(state: AssistantState) -> dict[str, Any]:
        # A fixed reply, no LLM call: nothing to hallucinate, nothing to jailbreak.
        return {"messages": [AIMessage(prompts.OUT_OF_SCOPE_REPLY)]}
