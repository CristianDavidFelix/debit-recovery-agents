"""Pure display helpers of the UI (no Streamlit import, so they are unit-tested)."""

from datetime import date
from typing import Any

NODE_LABELS = {
    "router": "Clasificando la consulta",
    "data_agent": "Consultando los datos del socio",
    "data_tools": "Leyendo la base de datos",
    "policy_agent": "Buscando en las políticas",
    "action_agent": "Preparando la acción",
    "prepare_action": "Verificando la acción contra las políticas",
    "human_review": "Esperando la aprobación de una persona",
    "action_tools": "Ejecutando la acción aprobada",
    "out_of_scope": "Fuera del alcance del asistente",
}
INTENT_LABELS = {
    "consulta_estado": "consulta de estado",
    "consulta_politica": "consulta de políticas",
    "solicitar_accion": "solicitud de acción",
    "fuera_de_alcance": "fuera de alcance",
}
ROLE_LABELS = {"operator": "Operador", "supervisor": "Supervisor"}
OUTCOME_LABELS = {
    "promise_to_pay": "Promesa de pago",
    "refused": "No acepta pagar",
    "wrong_number": "Número equivocado",
    "requested_human": "Pidió hablar con una persona",
    "dropped": "Llamada cortada",
    "no_answer": "Nadie contestó",
}
ESCALATION_LABELS = {
    "none": "Ninguna",
    "requested_human": "Pidió una persona",
    "disputes_debt": "Disputa la deuda",
    "vulnerability": "Situación de vulnerabilidad",
    "legal_action": "Menciona acciones legales",
}
SPEAKER_LABELS = {"agent": "Agente", "user": "Socio", "system": "Sistema"}
QUEUE_REASON_LABELS = {
    "invalid_input": "Datos de entrada inválidos",
    "validation_failed": "El análisis no pasó la validación",
}


def step_label(step: dict[str, Any]) -> str:
    """One line per graph step, e.g. 'Clasificando la consulta → consulta de estado'."""
    node = str(step["node"])
    label = NODE_LABELS.get(node, node)
    if step.get("intent"):
        label += f" → {INTENT_LABELS.get(step['intent'], step['intent'])}"
    if step.get("tool_calls"):
        label += ": " + ", ".join(f"`{name}`" for name in step["tool_calls"])
    return label


def error_text(detail: Any) -> str:
    """Readable text of an API error ``detail`` (a string, or FastAPI's 422 list)."""
    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict):
                field = ".".join(str(p) for p in item.get("loc", [])[1:])  # drop "body"
                parts.append(f"{field}: {item.get('msg')}" if field else str(item.get("msg")))
            else:
                parts.append(str(item))
        return "; ".join(parts)
    return str(detail)


def safe_markdown(text: str) -> str:
    """Escape ``$`` so amounts are not rendered as LaTeX by ``st.markdown``."""
    return text.replace("$", "\\$")


def short_time(iso: str) -> str:
    """'2026-12-05T10:59:51+00:00' -> '2026-12-05 10:59'."""
    return iso[:16].replace("T", " ")


def analysis_payload(
    *,
    summary: str,
    outcome: str,
    amount: float | None,
    promised_on: date | None,
    escalation: str,
    needs_followup: bool,
) -> dict[str, Any]:
    """The reviewer's form as a ``CallAnalysis`` JSON body. Amount and date are sent
    only for a promise to pay, so switching the outcome does not leave stale values."""
    promise = outcome == "promise_to_pay"
    return {
        "summary": summary.strip(),
        "outcome": outcome,
        "promised_amount_usd": f"{amount:.2f}" if promise and amount is not None else None,
        "promised_on": promised_on.isoformat() if promise and promised_on else None,
        "escalation_reason": escalation,
        "needs_human_followup": needs_followup,
    }
