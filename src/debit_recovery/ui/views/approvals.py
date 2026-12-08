"""Inbox of actions waiting for a reviewer, from every conversation: where a
supervisor works through what operators could not approve."""

import httpx
import streamlit as st

from debit_recovery.ui.client import ApiClient, ApiError
from debit_recovery.ui.components import decision_form
from debit_recovery.ui.format import error_text, safe_markdown, short_time

client: ApiClient = st.session_state.api_client

st.title("Aprobaciones pendientes")
st.caption(
    "Acciones que el asistente propuso y esperan a una persona. Las marcadas como "
    "supervisor no pueden aprobarse con el rol de operador."
)
if flash := st.session_state.pop("approvals_flash", None):
    kind, text = flash
    (st.success if kind == "success" else st.warning)(safe_markdown(text))

try:
    pending = client.pending_approvals()
except (ApiError, httpx.HTTPError) as error:
    st.error(f"No se pudo leer la bandeja: {error}")
    st.stop()
if not pending:
    st.info("No hay acciones pendientes de aprobación.")
    st.stop()

for item in pending:
    request = item["request"]
    with st.container(border=True):
        if request.get("requires_supervisor"):
            st.badge("Requiere supervisor", icon=":material/shield_person:", color="orange")
        st.markdown(f"**{safe_markdown(request['summary'])}**")
        st.caption(
            f"Solicitada {short_time(item['requested_at'])} UTC · conversación "
            f"`{item['thread_id']}`"
        )
        with st.expander("Detalle del plan"):
            st.json(request["plan"])
        submitted = decision_form(f"inbox-{item['thread_id']}")
    if submitted is None:
        continue
    try:
        result = client.decide(
            item["thread_id"],
            submitted.decision,
            submitted.reviewer,
            submitted.role,
            submitted.reason,
        )
    except ApiError as error:
        st.error(f"No se aplicó la decisión: {error_text(error.detail)}")
        continue
    if result["status"] == "waiting_for_review":
        reason = result["approval_request"].get("error", "La acción sigue pendiente.")
        st.session_state.approvals_flash = ("warning", reason)
    else:
        st.session_state.approvals_flash = ("success", result["answer"])
    st.rerun()
