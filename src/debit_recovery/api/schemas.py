"""Request and response bodies of the API (the public contract, separate from the
internal graph state)."""

from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from debit_recovery.postcall.models import CallAnalysis, CallRecord
from debit_recovery.postcall.processor import ProcessResult
from debit_recovery.postcall.repository import QueuedCall
from debit_recovery.service import PendingReview, TurnResult

ThreadId = str
THREAD_ID_PATTERN = r"^[\w-]{1,64}$"
# A shared Annotated alias, not a shared Field() instance: each model gets its own field.
Reviewer = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[\w.@-]+$")]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, examples=["¿Cuál es el estado de M0001?"])
    thread_id: ThreadId | None = Field(
        default=None,
        pattern=THREAD_ID_PATTERN,
        description="Continue this conversation. Omit to start a new one.",
    )


class StepEvent(BaseModel):
    """Progress of a turn, without data: tool RESULTS are never streamed, only the
    final answer is (data minimization: the client does not need raw member records)."""

    node: str
    intent: str | None = None
    tool_calls: list[str] = Field(default_factory=list)
    waiting_for_review: bool = False

    @classmethod
    def from_update(cls, node: str, update: Any) -> "StepEvent":
        if node == "__interrupt__":
            return cls(node="human_review", waiting_for_review=True)
        event = cls(node=node)
        if isinstance(update, dict):
            event.intent = update.get("intent")
            for message in update.get("messages", []):
                if isinstance(message, AIMessage):
                    event.tool_calls += [call["name"] for call in message.tool_calls]
        return event


class TurnResponse(BaseModel):
    thread_id: ThreadId
    status: Literal["answered", "waiting_for_review"]
    answer: str | None
    intent: str | None
    citations: list[str]
    approval_request: dict[str, Any] | None

    @classmethod
    def from_result(cls, result: TurnResult) -> "TurnResponse":
        return cls(
            thread_id=result.thread_id,
            status="answered" if result.pending_approval is None else "waiting_for_review",
            answer=result.answer,
            intent=result.intent,
            citations=result.citations,
            approval_request=result.pending_approval,
        )


class PendingReviewResponse(BaseModel):
    thread_id: ThreadId
    requested_at: str
    request: dict[str, Any]

    @classmethod
    def from_pending(cls, pending: PendingReview) -> "PendingReviewResponse":
        return cls(
            thread_id=pending.thread_id,
            requested_at=pending.requested_at,
            request=pending.request,
        )


class ErrorEvent(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    mode: Literal["demo", "llm"]
    model: str | None
    database: bool


# ----------------------------------------------------------------------------- post-call
class CallProcessedResponse(BaseModel):
    external_call_id: str
    status: Literal["saved", "duplicate", "queued_for_review"]
    call_id: int | None
    review_id: int | None
    issues: list[str]

    @classmethod
    def from_result(cls, result: ProcessResult) -> "CallProcessedResponse":
        if result.status == "error":  # the processor raises instead; never sent
            raise ValueError("an error result is not a response")
        return cls(
            external_call_id=result.external_call_id,
            status=result.status,
            call_id=result.call_id,
            review_id=result.review_id,
            issues=result.issues,
        )


class QueuedCallResponse(BaseModel):
    review_id: int
    queued_at: str
    reason: str
    issues: list[str]
    analysis: CallAnalysis | None
    call: CallRecord  # transcript masked
    status: str
    resolution: str | None
    resolved_by: str | None

    @classmethod
    def from_queued(cls, item: QueuedCall) -> "QueuedCallResponse":
        return cls(
            review_id=item.review_id,
            queued_at=item.queued_at,
            reason=item.reason,
            issues=item.issues,
            analysis=item.analysis,
            call=item.call,
            status=item.status,
            resolution=item.resolution,
            resolved_by=item.resolved_by,
        )


class ResolveRequest(BaseModel):
    reviewer: Reviewer
    analysis: CallAnalysis


class DismissRequest(BaseModel):
    reviewer: Reviewer


class ResolvedResponse(BaseModel):
    review_id: int
    resolution: Literal["saved", "dismissed"]
    call_id: int | None
