"""State of the assistant graph: the data every node reads and updates.

LangGraph passes the state to each node; a node returns only the keys it changes,
and LangGraph merges them in. ``messages`` uses the ``add_messages`` reducer, so a
node returning ``{"messages": [msg]}`` APPENDS ``msg`` instead of replacing the list.
"""

from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Intent = Literal["consulta_estado", "consulta_politica", "solicitar_accion", "fuera_de_alcance"]
ReviewerRole = Literal["operator", "supervisor"]


class PendingAction(TypedDict):
    """An action the model requested, planned and checked, waiting for a person."""

    tool_call_id: str
    plan: dict[str, Any]  # RetryPlan / AgreementPlan as JSON: what the reviewer sees


class Approval(PendingAction):
    """A pending action a person approved. The action tool executes exactly this plan."""

    reviewer: str
    role: ReviewerRole
    reason: str


class AssistantState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    intent: NotRequired[Intent]
    # Tool-calling rounds in the current turn; guards against infinite loops.
    tool_rounds: NotRequired[int]
    # Policy sources ("file.md > Section") behind the latest answer; empty when the
    # latest answer did not come from the policies. Read by the UI and the evals.
    citations: NotRequired[list[str]]
    # Human-in-the-loop: set by prepare_action and human_review, read by the action tools.
    pending_action: NotRequired[PendingAction | None]
    approval: NotRequired[Approval | None]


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


class PolicyAnswer(BaseModel):
    """Answer to a policy question, grounded in the retrieved policy excerpts."""

    # `answerable` comes first: the model commits to "the excerpts answer this" (or
    # not) BEFORE writing a fluent answer that could talk it into guessing.
    answerable: bool = Field(
        description="True only if the policy excerpts contain the answer to the question."
    )
    answer: str = Field(
        description="Answer in Spanish using only the excerpts. Empty if not answerable."
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Citation label of every excerpt used, copied exactly as written.",
    )


class ReviewDecision(BaseModel):
    """What the reviewer sends back to resume the graph: ``Command(resume={...})``."""

    decision: Literal["approve", "reject"]
    reviewer: str = Field(min_length=1, max_length=64, pattern=r"^[\w.@-]+$")
    role: ReviewerRole = "operator"
    reason: str = Field(default="", max_length=500)
