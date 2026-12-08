"""Pure display helpers of the UI (no Streamlit import, so they are unit-tested)."""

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
