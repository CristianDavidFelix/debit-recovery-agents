"""Reusable Streamlit widgets shared by the pages."""

from dataclasses import dataclass
from typing import Literal

import streamlit as st

from debit_recovery.ui.format import ROLE_LABELS

Decision = Literal["approve", "reject"]


@dataclass(frozen=True)
class ReviewInput:
    decision: Decision
    reviewer: str
    role: str
    reason: str


def decision_form(key: str) -> ReviewInput | None:
    """Reviewer, role, reason and Approve/Reject buttons. Returns the input when a
    button was pressed in this run, else None. The API validates the values."""
    with st.form(key):
        reviewer = st.text_input("Revisor", placeholder="ana.perez", key=f"{key}-reviewer")
        role = st.selectbox(
            "Rol", list(ROLE_LABELS), format_func=ROLE_LABELS.__getitem__, key=f"{key}-role"
        )
        reason = st.text_input("Motivo (opcional)", key=f"{key}-reason")
        approve_col, reject_col = st.columns(2)
        approve = approve_col.form_submit_button("Aprobar", type="primary", width="stretch")
        reject = reject_col.form_submit_button("Rechazar", width="stretch")
    if not (approve or reject):
        return None
    return ReviewInput("approve" if approve else "reject", reviewer.strip(), role, reason)
