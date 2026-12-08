"""Keyword rules behind ``DemoChatModel``.

Deliberately simple and readable: they only need to make the demo and the tests
behave sensibly for the example questions in the README and the eval dataset.
Real language understanding is the real LLM's job.

Structured-output rules are registered by schema *name* (``"RouteDecision"``), so
this module does not import the graph modules that define those schemas.
"""

import json
import re
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from debit_recovery.llm.demo_postcall import call_analysis
from debit_recovery.llm.demo_text import content_stems, normalize

MEMBER_ID_RE = re.compile(r"\bm\d{4}\b", re.IGNORECASE)
MONTHS_RE = re.compile(r"\b(\d{1,2})\s*mes(?:es)?\b")
INSTALLMENTS_RE = re.compile(r"\b(\d{1,2})\s*cuotas?\b")

ASK_FOR_MEMBER_ID = (
    "Para consultar esa información necesito el ID del socio (formato M0042). ¿Me lo indicas?"
)


# ----------------------------------------------------------------------------- helpers
def _human_texts(messages: list[BaseMessage]) -> list[str]:
    return [m.text for m in messages if isinstance(m, HumanMessage)]


def last_human_text(messages: list[BaseMessage]) -> str:
    texts = _human_texts(messages)
    return texts[-1] if texts else ""


def find_member_id(messages: list[BaseMessage]) -> str | None:
    """Most recent member ID the user mentioned, so follow-ups like
    '¿y sus llamadas?' still know who we are talking about."""
    for text in reversed(_human_texts(messages)):
        match = MEMBER_ID_RE.search(text)
        if match:
            return match.group().upper()
    return None


def _has_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in text for keyword in keywords)


# ----------------------------------------------------------------------------- routing
_ACTION_KEYWORDS = (
    "reintent",
    "reprogram",
    "volver a debitar",
    "crear un acuerdo",
    "crea un acuerdo",
    "registrar un acuerdo",
    "registra un acuerdo",
    "ofrecer un acuerdo",
    "ofrece un acuerdo",
    "quiero un acuerdo",
    "programar",
    "programa un",
    "agendar",
    "agenda un",
)
_POLICY_KEYWORDS = (
    "politica",
    "reglamento",
    "norma",
    "permitid",
    "se puede",
    "puedo llamar",
    "cuantos reintentos",
    "horario",
    "proteccion de datos",
    "datos personales",
    "requisito",
    # Rule-shaped questions without a member: limits, retention, escalation.
    "se permite",
    "minim",
    "maxim",
    "se conserva",
    "se escala",
    "verificar",
)
_STATUS_KEYWORDS = (
    "estado",
    "debito",
    "cuota",
    "llamada",
    "deuda",
    "debe",
    "socio",
    "acuerdo activo",
)


def classify_intent(messages: list[BaseMessage]) -> tuple[str, str]:
    """Return (intent, reasoning). Order matters: a question about the rules
    ("¿cuántos reintentos permite la política?") mentions actions too, so policy
    is checked first, then actions, then member data."""
    text = normalize(last_human_text(messages))
    if _has_any(text, _POLICY_KEYWORDS):
        return "consulta_politica", "The user asks about collection policies or rules."
    if _has_any(text, _ACTION_KEYWORDS):
        return "solicitar_accion", "The user asks to perform an action on a debit or agreement."
    if MEMBER_ID_RE.search(text) or _has_any(text, _STATUS_KEYWORDS):
        return "consulta_estado", "The user asks about a member's data, debits or calls."
    return "fuera_de_alcance", "The request is unrelated to debit collection."


def _route_decision(messages: list[BaseMessage]) -> dict[str, Any]:
    intent, reasoning = classify_intent(messages)
    return {"reasoning": reasoning, "intent": intent}


# The policy agent's context format (graphs/assistant/policy_rag.py).
_POLICY_DOCUMENT_RE = re.compile(
    r'<document citation="(?P<citation>[^"]+)">\n(?P<body>.*?)\n</document>', re.DOTALL
)
# Words that say "this is a question about rules" but not WHICH rule.
_QUESTION_STEMS = frozenset({"cuant", "polit", "norma", "regla", "permi", "puedo", "hacer"})
# Share of the question's key terms an excerpt must mention to count as an answer:
# 2 of 3 passes, 1 of 2 does not.
MIN_QUESTION_COVERAGE = 0.6


def _match_strength(question_stems: set[str], excerpt: str) -> tuple[float, int]:
    """(share of the question's key terms the excerpt mentions, how often it does)."""
    stems = content_stems(excerpt)
    coverage = len(question_stems & set(stems)) / len(question_stems)
    return coverage, sum(stem in question_stems for stem in stems)


def _policy_answer(messages: list[BaseMessage]) -> dict[str, Any]:
    """Stand-in for reading comprehension, based on word overlap.

    Picks the excerpt that mentions most of the question's key terms (then the one
    that mentions them most often; then the more relevant one) and quotes it. If no excerpt mentions
    enough of them, it reports "not answerable", like a real model should: e.g.
    "vacaciones del personal" shares "personal" with the data-protection policy but
    no excerpt talks about holidays. A real model writes a focused answer instead.
    """
    system = next((m.text for m in messages if isinstance(m, SystemMessage)), "")
    question = set(content_stems(last_human_text(messages))) - _QUESTION_STEMS
    excerpts = list(_POLICY_DOCUMENT_RE.finditer(system))
    if not question or not excerpts:
        return {"answerable": False, "answer": "", "citations": []}

    best = max(excerpts, key=lambda m: _match_strength(question, m["body"]))
    if _match_strength(question, best["body"])[0] < MIN_QUESTION_COVERAGE:
        return {"answerable": False, "answer": "", "citations": []}
    _header, _, body = best["body"].partition("\n")  # drop the "Title > Section" line
    return {
        "answerable": True,
        # Blank line: the excerpt may start with a list, which Markdown must see as one.
        "answer": f"Según la política:\n\n{body.strip()}",
        "citations": [best["citation"]],
    }


_STRUCTURED_RULES: dict[str, Callable[[list[BaseMessage]], dict[str, Any]]] = {
    "RouteDecision": _route_decision,
    "PolicyAnswer": _policy_answer,
    "CallAnalysis": call_analysis,
}


def structured_output(schema_name: str, messages: list[BaseMessage]) -> dict[str, Any]:
    try:
        rule = _STRUCTURED_RULES[schema_name]
    except KeyError:
        raise NotImplementedError(f"DemoChatModel has no rule for schema {schema_name!r}") from None
    return rule(messages)


# ----------------------------------------------------------------------------- tool use
def plan_tool_call(
    messages: list[BaseMessage], tool_names: tuple[str, ...]
) -> tuple[str, dict[str, Any]] | str:
    """Pick a tool and its arguments, or return a text reply asking for what is missing."""
    member_id = find_member_id(messages)
    if member_id is None:
        return ASK_FOR_MEMBER_ID

    text = normalize(last_human_text(messages))
    args: dict[str, Any]
    if "schedule_debit_retry" in tool_names:  # the action agent
        if "acuerdo" in text:
            match = INSTALLMENTS_RE.search(text)
            installments = int(match.group(1)) if match else 3
            return "create_payment_agreement", {
                "member_id": member_id,
                "installments": installments,
            }
        return "schedule_debit_retry", {"member_id": member_id}
    if "llamada" in text or "llamo" in text or "promet" in text:
        name, args = "get_last_call_outcome", {"member_id": member_id}
    elif "debito" in text or "fall" in text or "rechaz" in text:
        months_match = MONTHS_RE.search(text)
        months = int(months_match.group(1)) if months_match else 3
        name, args = "get_failed_debits", {"member_id": member_id, "months": months}
    else:
        name, args = "get_member_status", {"member_id": member_id}

    if name not in tool_names:
        return "No tengo una herramienta para responder eso."
    return name, args


def _trailing_tool_messages(messages: list[BaseMessage]) -> list[ToolMessage]:
    """Tool results that answer the most recent AI tool call."""
    results: list[ToolMessage] = []
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            results.append(message)
        elif isinstance(message, AIMessage):
            break
    return results[::-1]


def _usd(value: str) -> str:
    return f"${value} USD"


_STATUS_ES = {"active": "activo", "delinquent": "en mora", "closed": "cerrado"}
_REASON_ES = {
    "insufficient_funds": "fondos insuficientes",
    "account_closed": "cuenta cerrada",
    "invalid_account_data": "datos de cuenta incorrectos",
}
_OUTCOME_ES = {
    "promise_to_pay": "promesa de pago",
    "refused": "se negó a pagar",
    "wrong_number": "número equivocado",
    "requested_human": "pidió hablar con un asesor",
    "dropped": "llamada cortada",
    "no_answer": "no contestó",
}


def _describe(tool_name: str, payload: dict[str, Any]) -> str:
    if tool_name == "get_member_status":
        agreement = "Tiene" if payload["has_active_agreement"] else "No tiene"
        return (
            f"El socio {payload['member_id']} ({payload['full_name']}, {payload['cooperative']}) "
            f"está {_STATUS_ES[payload['status']]}. Cuota mensual: "
            f"{_usd(payload['monthly_installment_usd'])}. Débitos fallidos: "
            f"{payload['failed_debits_total']} por un total de "
            f"{_usd(payload['failed_amount_total_usd'])}. {agreement} un acuerdo de pago activo."
        )
    if tool_name == "get_failed_debits":
        debits = payload["failed_debits"]
        header = (
            f"Entre {payload['window_start']} y {payload['window_end']}, el socio "
            f"{payload['member_id']} tiene {len(debits)} débito(s) fallido(s)"
        )
        if not debits:
            return header + "."
        lines = [
            f"- {d['scheduled_on']}: {_usd(d['amount_usd'])} ({_REASON_ES[d['failure_reason']]})"
            for d in debits
        ]
        return f"{header}, total {_usd(payload['total_failed_usd'])}:\n" + "\n".join(lines)
    if tool_name == "get_last_call_outcome":
        text = (
            f"La última llamada fue el {payload['started_at'].replace('T', ' ')} "
            f"y el resultado fue: {_OUTCOME_ES[payload['outcome']]}."
        )
        if payload["outcome"] == "promise_to_pay":
            text += (
                f" Prometió pagar {_usd(payload['promised_amount_usd'])} "
                f"el {payload['promised_on']}."
            )
        return text
    if tool_name == "schedule_debit_retry":
        return (
            f"Listo: reintento #{payload['retry_id']} programado para el "
            f"{payload['scheduled_for']} por {_usd(payload['amount_usd'])} (cuota "
            f"{payload['installment_number']} del socio {payload['member_id']}). "
            f"Aprobado por {payload['approved_by']}."
        )
    if tool_name == "create_payment_agreement":
        return (
            f"Listo: acuerdo #{payload['agreement_id']} creado para el socio "
            f"{payload['member_id']}: {payload['installments']} cuotas de hasta "
            f"{_usd(payload['installment_usd'])} (total {_usd(payload['total_usd'])}), primer "
            f"pago hasta el {payload['first_due_on']}. Aprobado por {payload['approved_by']}."
        )
    return json.dumps(payload, ensure_ascii=False)


_PLAIN_RESULTS_ES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"No member found with ID (\w+)\."), r"No encontré un socio con el ID \1."),
    (
        re.compile(r"Member (\w+) has no recorded calls\."),
        r"El socio \1 no tiene llamadas registradas.",
    ),
    (re.compile(r"Blocked: (.+)", re.DOTALL), r"No se ejecutó la acción: \1"),
    (re.compile(r"Refused: .+", re.DOTALL), "No se ejecutó la acción: no estaba aprobada."),
)


def _translate_plain_result(text: str) -> str:
    """Tools speak English (like the code); the end user reads Spanish."""
    for pattern, spanish in _PLAIN_RESULTS_ES:
        if pattern.fullmatch(text):
            return pattern.sub(spanish, text)
    return "La herramienta devolvió un error. Revisa los datos de la consulta."


def summarize_tool_results(messages: list[BaseMessage]) -> str:
    """Turn the JSON returned by the tools into a short Spanish answer."""
    parts: list[str] = []
    for message in _trailing_tool_messages(messages):
        try:
            payload = json.loads(message.text)
        except json.JSONDecodeError:
            parts.append(_translate_plain_result(message.text))  # not found, errors...
            continue
        parts.append(_describe(message.name or "", payload))
    return "\n\n".join(parts) if parts else "No obtuve resultados."


def free_text_answer(messages: list[BaseMessage]) -> str:
    return "Modo demo: no hay un modelo de lenguaje real configurado para esta respuesta."
