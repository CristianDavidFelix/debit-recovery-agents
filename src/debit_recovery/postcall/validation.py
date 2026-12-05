"""Deterministic checks of an LLM call analysis, before anything is saved.

Pydantic already guarantees types and allowed values; these rules check what a
schema cannot: consistency between fields, plausibility, grounding in what the
member actually said, and that the summary carries no personal data.

Issues are written in English for the model: on a retry they are sent back to it
as feedback ("fix these problems"), and they are stored with calls queued for
human review.
"""

import re
from datetime import timedelta
from decimal import Decimal, InvalidOperation

from debit_recovery.guardrails import contains_pii
from debit_recovery.postcall.models import CallAnalysis, CallRecord

# Data-quality limits, not collection policy: a promise further away than this, or a
# summary longer than this, is almost certainly an extraction error.
MAX_PROMISE_HORIZON_DAYS = 60
MAX_SUMMARY_CHARS = 600

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d{1,2})?")


def amounts_said_by_member(call: CallRecord) -> set[Decimal]:
    """Every number the member (not the agent) said, as an amount."""
    amounts = set()
    for turn in call.transcript:
        if turn.role != "user":
            continue
        for raw in _NUMBER_RE.findall(turn.text):
            try:
                amounts.add(Decimal(raw.replace(",", ".")))
            except InvalidOperation:  # pragma: no cover - the regex only matches numbers
                continue
    return amounts


def validate_analysis(analysis: CallAnalysis, call: CallRecord) -> list[str]:
    issues: list[str] = []
    call_day = call.started_at.date()

    if analysis.outcome == "promise_to_pay":
        amount, promised_on = analysis.promised_amount_usd, analysis.promised_on
        if amount is None or amount <= 0:
            issues.append("outcome is promise_to_pay but promised_amount_usd is missing.")
        elif amount not in amounts_said_by_member(call):
            issues.append(
                f"promised_amount_usd {amount} is not an amount the member said; use the "
                "amount the member committed to, not the amount the agent mentioned."
            )
        if promised_on is None:
            issues.append("outcome is promise_to_pay but promised_on is missing.")
        elif promised_on < call_day:
            issues.append(f"promised_on {promised_on} is before the call date {call_day}.")
        elif promised_on > call_day + timedelta(days=MAX_PROMISE_HORIZON_DAYS):
            issues.append(
                f"promised_on {promised_on} is more than {MAX_PROMISE_HORIZON_DAYS} days "
                f"after the call date {call_day}; check the year and month."
            )
    elif analysis.promised_amount_usd is not None or analysis.promised_on is not None:
        issues.append("only promise_to_pay may have a promised amount or date; set them to null.")

    if analysis.outcome == "requested_human" and analysis.escalation_reason != "requested_human":
        issues.append("outcome requested_human requires escalation_reason requested_human.")
    if analysis.needs_human_followup != (analysis.escalation_reason != "none"):
        issues.append(
            "needs_human_followup must be true exactly when escalation_reason is not 'none'."
        )

    summary = analysis.summary.strip()
    if not summary:
        issues.append("summary is empty.")
    elif len(summary) > MAX_SUMMARY_CHARS:
        issues.append(f"summary is longer than {MAX_SUMMARY_CHARS} characters.")
    if contains_pii(summary):
        issues.append("summary contains personal data (phone, ID, account or email); remove it.")
    return issues
