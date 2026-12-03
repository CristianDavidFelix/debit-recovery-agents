"""State of the assistant graph: the data every node reads and updates.

LangGraph passes the state to each node; a node returns only the keys it changes,
and LangGraph merges them in. ``messages`` uses the ``add_messages`` reducer, so a
node returning ``{"messages": [msg]}`` APPENDS ``msg`` instead of replacing the list.
"""

from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Intent = Literal["consulta_estado", "consulta_politica", "solicitar_accion", "fuera_de_alcance"]


class AssistantState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    intent: NotRequired[Intent]
    # Tool-calling rounds in the current turn; guards against infinite loops.
    tool_rounds: NotRequired[int]


class RouteDecision(BaseModel):
    """Classification of the user's latest message."""

    # `reasoning` comes BEFORE `intent` on purpose: the model generates fields in
    # order, so it explains first and then commits to a label (a tiny chain of thought).
    reasoning: str = Field(description="One short sentence explaining the classification.")
    intent: Intent = Field(
        description=(
            "consulta_estado: data about a specific member, their debits or calls. "
            "consulta_politica: questions about collection policies and rules. "
            "solicitar_accion: requests to schedule a debit retry or create a payment agreement. "
            "fuera_de_alcance: anything else."
        )
    )
