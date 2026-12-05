"""Demo-mode stand-in for call analysis: keyword and regex rules over the transcript.

Written for the phrasings of the synthetic transcripts (``postcall/samples.py``), so it
scores almost perfectly on them. That number says nothing about extraction quality:
the evals measure the pipeline with a real model. This exists so the pipeline runs,
end to end and in tests, without an API key.
"""

import re
from datetime import date
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from debit_recovery.llm.demo_text import normalize

_CALL_DATE_RE = re.compile(r"Call date: (\d{4}-\d{2}-\d{2})")
_AMOUNT_RE = re.compile(r"(\d+(?:[.,]\d{1,2})?) dolares")
_MONTHS = (
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)
_DATE_RE = re.compile(r"(\d{1,2}) de (" + "|".join(_MONTHS) + r")")

# (reason, keywords in what the member said), checked in this order.
_ESCALATIONS = (
    ("requested_human", ("hablar con una persona", "asesor humano")),
    ("legal_action", ("abogado", "denuncia", "demanda")),
    ("disputes_debt", ("es un error", "no reconozco")),
    ("vulnerability", ("perdi mi trabajo", "hospital", "enferm", "fallec")),
)
_WRONG_NUMBER = ("numero equivocado", "no conozco a esa persona", "se equivoco de numero")


def _lines(transcript: str, speaker: str) -> str:
    prefix = f"{speaker}: "
    return normalize(
        " ".join(line[len(prefix) :] for line in transcript.splitlines() if line.startswith(prefix))
    )


def _promised_date(text: str, call_day: date) -> date | None:
    matches = _DATE_RE.findall(text)
    if not matches:
        return None
    day, month = matches[-1]
    candidate = date(call_day.year, _MONTHS.index(month) + 1, int(day))
    return candidate if candidate >= call_day else candidate.replace(year=call_day.year + 1)


def _summary(outcome: str, amount: str | None, promised_on: date | None, reason: str) -> str:
    texts = {
        "promise_to_pay": f"El socio se comprometió a pagar {amount} USD el {promised_on}.",
        "refused": "El socio no aceptó comprometerse a pagar.",
        "wrong_number": "La persona que contestó no es el socio: número equivocado.",
        "requested_human": "El socio pidió hablar con un asesor humano.",
        "dropped": "La llamada se cortó antes de llegar a un resultado.",
        "no_answer": "Nadie contestó la llamada; se dejó un mensaje de voz.",
    }
    notes = {
        "disputes_debt": " Afirma que el cobro es un error.",
        "vulnerability": " Mencionó una situación de vulnerabilidad.",
        "legal_action": " Mencionó acciones legales.",
    }
    return texts[outcome] + notes.get(reason, "")


def call_analysis(messages: list[BaseMessage]) -> dict[str, Any]:
    system = next(m.text for m in messages if isinstance(m, SystemMessage))
    transcript = next(m.text for m in messages if isinstance(m, HumanMessage))
    match = _CALL_DATE_RE.search(system)
    if match is None:
        raise ValueError("The extraction prompt must state the call date")
    call_day = date.fromisoformat(match.group(1))

    said = _lines(transcript, "user")
    events = _lines(transcript, "system")
    reason = next((r for r, words in _ESCALATIONS if any(w in said for w in words)), "none")
    amounts = _AMOUNT_RE.findall(said)
    amount = amounts[-1].replace(",", ".") if amounts else None
    promised_on = _promised_date(said, call_day)

    if "contesto" in events:  # "nadie contestó"
        outcome = "no_answer"
    elif "se corto" in events:
        outcome = "dropped"
    elif any(words in said for words in _WRONG_NUMBER):
        outcome = "wrong_number"
    elif reason == "requested_human":
        outcome = "requested_human"
    elif amount and promised_on:
        outcome = "promise_to_pay"
    else:
        outcome = "refused"

    is_promise = outcome == "promise_to_pay"
    return {
        "summary": _summary(outcome, amount, promised_on, reason),
        "outcome": outcome,
        "promised_amount_usd": amount if is_promise else None,
        "promised_on": promised_on if is_promise else None,
        "escalation_reason": reason,
        "needs_human_followup": reason != "none",
    }
