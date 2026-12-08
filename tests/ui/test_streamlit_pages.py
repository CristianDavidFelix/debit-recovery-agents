"""The approvals inbox and the post-call review page, driven with AppTest against the
real API in memory."""

from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from debit_recovery.postcall.samples import load_calls
from debit_recovery.ui.client import ApiClient

APP = Path(__file__).resolve().parents[2] / "src" / "debit_recovery" / "ui" / "app.py"
TRANSCRIPTS = Path(__file__).resolve().parents[2] / "data" / "transcripts"
CALLS = {c.external_call_id: c for c in load_calls(TRANSCRIPTS / "calls.jsonl")}


def open_page(client: TestClient, page: str) -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state["api_client"] = ApiClient(client)
    app.run()  # the first run registers the pages
    return app.switch_page(f"views/{page}").run()


def texts(app: AppTest) -> str:
    blocks = [*app.markdown, *app.info, *app.success, *app.warning, *app.error, *app.caption]
    return "\n".join(block.value for block in blocks)


def button(app: AppTest, label: str):  # type: ignore[no-untyped-def]
    return next(b for b in app.button if b.label == label)


# ----------------------------------------------------------------------------- approvals
def test_inbox_is_empty_without_pending_actions(client: TestClient) -> None:
    app = open_page(client, "approvals.py")

    assert not app.exception
    assert "No hay acciones pendientes de aprobación." in texts(app)


def test_action_from_a_chat_is_approved_in_the_inbox(client: TestClient) -> None:
    list(ApiClient(client).chat("Programa un reintento del débito de M0008", "inbox-1"))
    app = open_page(client, "approvals.py")
    assert "Reintentar el débito de la cuota 5 del socio M0008" in texts(app)
    assert "`inbox-1`" in texts(app)

    app.text_input[0].input("sup.vera")
    app.selectbox[0].set_value("supervisor")
    button(app, "Aprobar").click().run()

    assert not app.exception
    assert "Aprobado por supervisor:sup.vera" in texts(app)
    assert "No hay acciones pendientes de aprobación." in texts(app)


# ----------------------------------------------------------------------------- call reviews
def queue_call(client: TestClient, call_id: str, **changes: object) -> None:
    call = CALLS[call_id].model_copy(update=changes)
    client.app.state.postcall.process(call)  # type: ignore[attr-defined]


def test_review_page_shows_the_issue_and_the_masked_transcript(client: TestClient) -> None:
    queue_call(client, "call-0009", member_id="M9999")  # says a phone number aloud
    app = open_page(client, "call_reviews.py")

    page = texts(app)
    assert not app.exception
    assert "unknown member_id M9999" in page
    assert "[PHONE ***" in page
    assert "0900" not in page


def test_unknown_member_cannot_be_saved_but_can_be_dismissed(client: TestClient) -> None:
    queue_call(client, "call-0002", member_id="M9999")
    app = open_page(client, "call_reviews.py")
    app.text_area[0].input("El socio no puede pagar.")
    app.text_input[0].input("ana.perez")

    button(app, "Guardar análisis").click().run()
    assert "No se aplicó la revisión" in texts(app)
    assert "unknown member_id" in texts(app)

    button(app, "Descartar llamada").click().run()
    assert "Revisión #1 descartada." in texts(app)
    assert "No hay llamadas pendientes de revisión." in texts(app)


def test_reviewer_saves_a_corrected_analysis(client: TestClient) -> None:
    queue_call(client, "call-0001", transcript=[])  # arrived without its transcript
    app = open_page(client, "call_reviews.py")
    assert "La llamada llegó sin transcripción." in texts(app)

    app.selectbox[1].set_value("dropped")  # [0] picks the call, [1] is the outcome
    app.text_area[0].input("La llamada llegó sin transcripción utilizable.")
    app.text_input[0].input("ana.perez")
    button(app, "Guardar análisis").click().run()

    assert not app.exception
    assert "Revisión #1 guardada como llamada" in texts(app)
