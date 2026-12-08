"""Post-call review queue: calls whose analysis the pipeline could not validate.

The reviewer reads the masked transcript, corrects the model's analysis (the form
starts from it) and saves it, or dismisses the call. Saving goes through the same
validation as the model, so the API may answer with the checks that failed.
"""

from datetime import date

import httpx
import streamlit as st

from debit_recovery.ui.client import ApiClient, ApiError
from debit_recovery.ui.format import (
    ESCALATION_LABELS,
    OUTCOME_LABELS,
    QUEUE_REASON_LABELS,
    SPEAKER_LABELS,
    analysis_payload,
    error_text,
    safe_markdown,
)

client: ApiClient = st.session_state.api_client

st.title("Revisión post-llamada")
st.caption(
    "Llamadas cuyo análisis automático no pasó la validación. Los teléfonos, cédulas "
    "y cuentas aparecen enmascarados."
)
if flash := st.session_state.pop("reviews_flash", None):
    st.success(flash)

try:
    reviews = {item["review_id"]: item for item in client.pending_call_reviews()}
except (ApiError, httpx.HTTPError) as error:
    st.error(f"No se pudo leer la cola: {error}")
    st.stop()
if not reviews:
    st.info("No hay llamadas pendientes de revisión.")
    st.stop()

review_id = st.selectbox(
    "Llamada",
    list(reviews),
    format_func=lambda rid: (
        f"#{rid} · {reviews[rid]['call']['external_call_id']} · socio "
        f"{reviews[rid]['call']['member_id']}"
    ),
)
item = reviews[review_id]
call = item["call"]

st.markdown(f"**Motivo:** {QUEUE_REASON_LABELS.get(item['reason'], item['reason'])}")
for issue in item["issues"]:
    st.warning(issue)
st.caption(f"Inicio {call['started_at'].replace('T', ' ')} · {call['duration_seconds']} s")
with st.container(height=280, border=True):
    if not call["transcript"]:
        st.caption("La llamada llegó sin transcripción.")
    for turn in call["transcript"]:
        speaker = SPEAKER_LABELS.get(turn["role"], turn["role"])
        st.markdown(f"**{speaker}:** {safe_markdown(turn['text'])}")

model = item["analysis"] or {}  # the model's last attempt, if it got that far
outcomes, escalations = list(OUTCOME_LABELS), list(ESCALATION_LABELS)
with st.form(f"resolve-{review_id}"):
    st.markdown("**Análisis**" + (" (propuesta del modelo, corrígela)" if model else ""))
    outcome = st.selectbox(
        "Resultado",
        outcomes,
        index=outcomes.index(model.get("outcome", "no_answer")),
        format_func=OUTCOME_LABELS.__getitem__,
    )
    amount_col, date_col = st.columns(2)
    amount = amount_col.number_input(
        "Monto prometido (USD)",
        value=float(model["promised_amount_usd"]) if model.get("promised_amount_usd") else None,
        min_value=0.0,
        step=1.0,
        format="%.2f",
    )
    promised_on = date_col.date_input(
        "Fecha prometida",
        value=date.fromisoformat(model["promised_on"]) if model.get("promised_on") else None,
    )
    escalation = st.selectbox(
        "Escalamiento",
        escalations,
        index=escalations.index(model.get("escalation_reason", "none")),
        format_func=ESCALATION_LABELS.__getitem__,
    )
    needs_followup = st.checkbox(
        "Requiere seguimiento de una persona", value=model.get("needs_human_followup", False)
    )
    summary = st.text_area("Resumen", value=model.get("summary", ""), max_chars=600)
    reviewer = st.text_input("Revisor", placeholder="ana.perez")
    save_col, dismiss_col = st.columns(2)
    save = save_col.form_submit_button("Guardar análisis", type="primary", width="stretch")
    dismiss = dismiss_col.form_submit_button("Descartar llamada", width="stretch")

try:
    if save:
        payload = analysis_payload(
            summary=summary,
            outcome=outcome,
            amount=amount,
            promised_on=promised_on if isinstance(promised_on, date) else None,
            escalation=escalation,
            needs_followup=needs_followup,
        )
        result = client.resolve_call_review(review_id, reviewer.strip(), payload)
        st.session_state.reviews_flash = (
            f"Revisión #{review_id} guardada como llamada {result['call_id']}."
        )
        st.rerun()
    if dismiss:
        client.dismiss_call_review(review_id, reviewer.strip())
        st.session_state.reviews_flash = f"Revisión #{review_id} descartada."
        st.rerun()
except ApiError as error:
    detail = error.detail if isinstance(error.detail, list) else [error.detail]
    st.error("No se aplicó la revisión:\n\n" + "\n".join(f"- {error_text([d])}" for d in detail))
