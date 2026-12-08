"""The Streamlit app end to end: AppTest drives the UI, which calls the real API in
memory through the TestClient (no browser, no network)."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from debit_recovery.ui.client import ApiClient

APP = Path(__file__).resolve().parents[2] / "src" / "debit_recovery" / "ui" / "app.py"


def start(api: ApiClient) -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state["api_client"] = api
    return app.run()


@pytest.fixture
def app(client: TestClient) -> AppTest:
    return start(ApiClient(client))


def send(app: AppTest, text: str) -> AppTest:
    return app.chat_input[0].set_value(text).run()


def markdown_of(app: AppTest) -> str:
    return "\n".join(block.value for block in app.markdown)


def test_app_starts_connected_to_the_api(app: AppTest) -> None:
    assert not app.exception
    assert "API conectada (demo, sin LLM)" in "\n".join(c.value for c in app.sidebar.caption)


def test_question_is_answered_with_its_steps(app: AppTest) -> None:
    send(app, "¿Cuál es el estado del socio M0001?")

    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert "M0001" in markdown_of(app)
    assert "Pasos del agente (4)" in [e.label for e in app.expander]
    assert app.session_state["thread_id"]


def test_action_is_approved_from_the_card(app: AppTest) -> None:
    send(app, "Programa un reintento del débito de M0008")
    assert app.session_state["pending"] is not None
    assert app.chat_input[0].disabled  # no chatting while a decision is pending

    app.text_input[0].input("ana.perez")
    next(b for b in app.button if b.label == "Aprobar").click().run()

    assert not app.exception
    assert app.session_state["pending"] is None
    assert "Aprobado por operator:ana.perez" in markdown_of(app)


def test_invalid_reviewer_keeps_the_action_pending(app: AppTest) -> None:
    send(app, "Programa un reintento del débito de M0008")

    app.text_input[0].input("ana perez")  # spaces are not allowed
    next(b for b in app.button if b.label == "Rechazar").click().run()

    assert app.session_state["pending"] is not None
    assert "reviewer" in app.error[0].value


def test_api_down_is_reported_not_crashed() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    app = start(
        ApiClient(httpx.Client(base_url="http://api", transport=httpx.MockTransport(refuse)))
    )
    # Check the sidebar before sending: after a page calls st.rerun(), AppTest (1.68)
    # drops the entry script's sidebar elements. A real browser keeps them (checked).
    assert "API no disponible" in "\n".join(c.value for c in app.sidebar.caption)

    send(app, "hola")

    assert not app.exception
    assert "No se pudo conectar con la API" in markdown_of(app)
