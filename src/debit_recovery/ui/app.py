"""Entry point of the Streamlit UI.

    uv run streamlit run src/debit_recovery/ui/app.py

Each browser session gets the shared API client in ``st.session_state["api_client"]``;
tests put their own there before the first run.
"""

import httpx
import streamlit as st

from debit_recovery.config import get_settings
from debit_recovery.ui.client import ApiClient, ApiError

st.set_page_config(page_title="Debit Recovery Agents", page_icon=":material/support_agent:")


@st.cache_resource
def shared_client() -> ApiClient:
    """One HTTP client (connection pool) for the whole process."""
    return ApiClient.from_settings(get_settings())


if "api_client" not in st.session_state:
    st.session_state.api_client = shared_client()
client: ApiClient = st.session_state.api_client

with st.sidebar:
    try:
        health = client.health()
        mode = "demo, sin LLM" if health["mode"] == "demo" else health["model"]
        st.caption(f":material/check_circle: API conectada ({mode})")
    except (httpx.HTTPError, ApiError):  # API down or misconfigured: say so, keep the UI
        st.caption(f":material/error: API no disponible en {get_settings().api_url}")
    st.caption("Datos 100 % sintéticos: cooperativas y socios ficticios.")

# The page scripts live in views/, NOT pages/: a pages/ folder next to the entry
# script switches on Streamlit's legacy multipage mode, and opening /approvals
# directly then runs the page WITHOUT this script (no api_client). Found in the
# browser; AppTest always starts from the entry script, so it did not show it.
pages = [
    st.Page("views/chat.py", title="Asistente", icon=":material/chat:", default=True),
    st.Page("views/approvals.py", title="Aprobaciones", icon=":material/gavel:"),
    st.Page("views/call_reviews.py", title="Revisión post-llamada", icon=":material/call:"),
]
st.navigation(pages).run()
