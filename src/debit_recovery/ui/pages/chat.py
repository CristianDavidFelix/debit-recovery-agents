"""Chat with the assistant: streamed steps, answers with sources, and the approval
card when the assistant proposes an action."""

from typing import Any

import httpx
import streamlit as st

from debit_recovery.ui.client import ApiClient, ApiError
from debit_recovery.ui.format import ROLE_LABELS, error_text, safe_markdown, step_label

client: ApiClient = st.session_state.api_client
state = st.session_state
state.setdefault("thread_id", None)
state.setdefault("messages", [])  # {"role", "content", "steps"}
state.setdefault("pending", None)  # TurnResponse waiting for review


def show_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        if message.get("steps"):
            with st.expander(f"Pasos del agente ({len(message['steps'])})"):
                for step in message["steps"]:
                    st.markdown(f"- {step}")
        st.markdown(safe_markdown(message["content"]))


def run_turn(prompt: str) -> None:
    """Send a message and show its steps live; store the outcome in the session."""
    steps: list[str] = []
    answer: str | None = None
    with st.chat_message("assistant"), st.status("Pensando…") as status:
        try:
            for event in client.chat(prompt, state.thread_id):
                if event.event == "thread":
                    state.thread_id = event.data["thread_id"]
                elif event.event == "step":
                    steps.append(step_label(event.data))
                    status.write(steps[-1])
                elif event.event == "answer":
                    answer = event.data["answer"]
                elif event.event == "approval_required":
                    state.pending = event.data
                    answer = "Propuse una acción; necesita la aprobación de una persona."
                elif event.event == "error":
                    answer = f"Error: {event.data['message']}"
            status.update(label="Listo", state="complete")
        except ApiError as error:
            status.update(label="No se pudo responder", state="error")
            answer = f"Error de la API: {error_text(error.detail)}"
        except httpx.HTTPError:
            status.update(label="Sin conexión", state="error")
            answer = "No se pudo conectar con la API. ¿Está corriendo?"
    state.messages.append(
        {"role": "assistant", "content": answer or "(sin respuesta)", "steps": steps}
    )


def approval_card(pending: dict[str, Any]) -> None:
    request = pending["approval_request"]
    with st.container(border=True):
        st.markdown("**:material/gavel: Acción pendiente de aprobación**")
        st.markdown(safe_markdown(request["summary"]))
        if request.get("requires_supervisor"):
            st.warning("Esta acción requiere la aprobación de un supervisor.")
        if request.get("error"):
            st.error(request["error"])
        with st.expander("Detalle del plan"):
            st.json(request["plan"])
        with st.form("review"):
            reviewer = st.text_input("Revisor", placeholder="ana.perez")
            role = st.selectbox("Rol", list(ROLE_LABELS), format_func=ROLE_LABELS.__getitem__)
            reason = st.text_input("Motivo (opcional)")
            approve_col, reject_col = st.columns(2)
            approve = approve_col.form_submit_button("Aprobar", type="primary", width="stretch")
            reject = reject_col.form_submit_button("Rechazar", width="stretch")
    if not (approve or reject):
        return
    try:
        result = client.decide(
            pending["thread_id"], "approve" if approve else "reject", reviewer.strip(), role, reason
        )
    except ApiError as error:
        st.error(f"No se aplicó la decisión: {error_text(error.detail)}")
        return
    if result["status"] == "waiting_for_review":  # the graph asked again (e.g. supervisor)
        state.pending = result
    else:
        state.pending = None
        state.messages.append({"role": "assistant", "content": result["answer"], "steps": []})
    st.rerun()


st.title("Asistente de cobranza")
st.caption(
    "Consulta el estado de un socio (p. ej. M0001), pregunta por las políticas de cobranza "
    "o pide una acción, como programar un reintento del débito."
)
with st.sidebar:
    if st.button("Nueva conversación", icon=":material/add_comment:"):
        state.thread_id, state.messages, state.pending = None, [], None
        st.rerun()
    if state.thread_id:
        st.caption(f"Conversación `{state.thread_id}`")

for message in state.messages:
    show_message(message)
if state.pending is not None:
    approval_card(state.pending)

prompt = st.chat_input(
    "Escribe tu consulta…" if state.pending is None else "Decide primero la acción pendiente",
    disabled=state.pending is not None,
)
if prompt:
    state.messages.append({"role": "user", "content": prompt, "steps": []})
    show_message(state.messages[-1])
    run_turn(prompt)
    st.rerun()  # redraw from history (and show the approval card, if any)
