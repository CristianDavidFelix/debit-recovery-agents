"""Data models of the post-call pipeline.

``CallRecord`` is what a voice platform sends when a call ends (shape inspired by
typical "call ended" webhooks: an ID, timing and a turn-by-turn transcript).
``CallAnalysis`` is what the LLM extracts from it. ``ExpectedAnalysis`` is the
hand-checked ground truth of the synthetic transcripts, used by tests and evals.
"""

from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from debit_recovery.data.models import CallOutcomeValue

Speaker = Literal["agent", "user", "system"]
# Escalation triggers of policy POL-COB-005 that can be detected in a single call.
EscalationReason = Literal[
    "none", "requested_human", "disputes_debt", "vulnerability", "legal_action"
]


class TranscriptTurn(BaseModel):
    role: Speaker
    text: str


class CallRecord(BaseModel):
    """A finished collection call, as received from the voice platform."""

    external_call_id: str = Field(min_length=1, max_length=64)
    member_id: str
    started_at: datetime
    duration_seconds: int = Field(ge=0)
    transcript: list[TranscriptTurn]

    def transcript_text(self) -> str:
        return "\n".join(f"{turn.role}: {turn.text}" for turn in self.transcript)


class CallAnalysis(BaseModel):
    """Structured analysis of one collection call."""

    # `summary` first: writing it makes the model read the whole call before labelling.
    summary: str = Field(
        description="2-3 sentences in Spanish for a collections operator: what happened and "
        "what was agreed. No names, phone numbers, ID numbers or account numbers."
    )
    outcome: CallOutcomeValue = Field(
        description="promise_to_pay: the member committed to pay an amount on a date. "
        "refused: the member did not agree to pay, for any reason. "
        "wrong_number: the person is not the member. "
        "requested_human: the member asked to talk to a person. "
        "dropped: the call ended before any outcome. "
        "no_answer: nobody answered."
    )
    promised_amount_usd: Decimal | None = Field(
        default=None, description="Amount the member promised to pay, only for promise_to_pay."
    )
    promised_on: date | None = Field(
        default=None, description="Date the member promised to pay, only for promise_to_pay."
    )
    escalation_reason: EscalationReason = Field(
        description="requested_human: asked for a person. disputes_debt: says the debt or "
        "debit is wrong or already paid. vulnerability: serious illness, job loss, death "
        "in the family or similar. legal_action: mentions a lawyer, a complaint or a "
        "lawsuit. none: no escalation trigger."
    )
    needs_human_followup: bool = Field(
        description="True if a person must contact the member (any escalation reason)."
    )


class ExpectedAnalysis(BaseModel):
    """Ground truth for one synthetic call (everything but the free-text summary)."""

    external_call_id: str
    outcome: CallOutcomeValue
    promised_amount_usd: Decimal | None = None
    promised_on: date | None = None
    escalation_reason: EscalationReason = "none"
    needs_human_followup: bool = False
