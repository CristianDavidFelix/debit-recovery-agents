"""The UI's API client against the real API in memory (FastAPI TestClient)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from debit_recovery.api import create_app
from debit_recovery.config import Settings
from debit_recovery.postcall.samples import load_calls
from debit_recovery.ui.client import ApiClient, ApiError

TRANSCRIPTS = Path(__file__).resolve().parents[2] / "data" / "transcripts"
CALLS = {c.external_call_id: c for c in load_calls(TRANSCRIPTS / "calls.jsonl")}


@pytest.fixture
def api(client: TestClient) -> ApiClient:
    return ApiClient(client)


def test_chat_streams_events_until_the_answer(api: ApiClient) -> None:
    events = list(api.chat("¿Cuál es el estado del socio M0001?", "ui-1"))

    assert events[0].event == "thread"
    assert events[0].data == {"thread_id": "ui-1"}
    assert events[-1].event == "answer"
    assert {e.event for e in events[1:-1]} == {"step"}


def test_action_approval_round_trip(api: ApiClient) -> None:
    *_, paused = api.chat("Programa un reintento del débito de M0008", "ui-2")
    assert paused.event == "approval_required"
    assert [p["thread_id"] for p in api.pending_approvals()] == ["ui-2"]

    result = api.decide("ui-2", "approve", "ana.perez", "operator", "Confirmó fondos")

    assert result["status"] == "answered"
    assert api.pending_approvals() == []


def test_api_errors_become_api_error(api: ApiClient) -> None:
    list(api.chat("Programa un reintento del débito de M0008", "ui-3"))

    with pytest.raises(ApiError) as busy:
        list(api.chat("hola", "ui-3"))
    with pytest.raises(ApiError) as invalid:
        api.decide("ui-3", "approve", "not valid!", "operator")

    assert busy.value.status_code == 409
    assert invalid.value.status_code == 422
    assert isinstance(invalid.value.detail, list)


def test_client_sends_the_configured_api_key(settings: Settings) -> None:
    settings.api_auth_key = SecretStr("ui-test-key")
    with TestClient(create_app(settings)) as http:
        anonymous = ApiClient(http)
        with pytest.raises(ApiError, match="401"):
            anonymous.pending_approvals()

        http.headers["X-API-Key"] = "ui-test-key"  # what from_settings configures
        assert ApiClient(http).pending_approvals() == []


def test_from_settings_configures_url_and_key(settings: Settings) -> None:
    settings.api_url = "http://api.example:9000"
    settings.api_auth_key = SecretStr("k")

    http = ApiClient.from_settings(settings)._http

    assert str(http.base_url) == "http://api.example:9000"
    assert http.headers["X-API-Key"] == "k"


def queue_call(client: TestClient, call_id: str, **changes: object) -> None:
    """Put a call in the post-call review queue through the app's own pipeline."""
    call = CALLS[call_id].model_copy(update=changes)
    assert client.app.state.postcall.process(call).status == "queued_for_review"  # type: ignore[attr-defined]


def test_call_review_queue_round_trip(client: TestClient, api: ApiClient) -> None:
    queue_call(client, "call-0002", member_id="M9999")  # unknown member
    queue_call(client, "call-0001", transcript=[])  # unusable input
    first, second = api.pending_call_reviews()
    dropped = {
        "summary": "Llamada sin transcripción.",
        "outcome": "dropped",
        "promised_amount_usd": None,
        "promised_on": None,
        "escalation_reason": "none",
        "needs_human_followup": False,
    }

    with pytest.raises(ApiError) as unknown_member:
        api.resolve_call_review(first["review_id"], "ana.perez", dropped)
    dismissed = api.dismiss_call_review(first["review_id"], "ana.perez")
    saved = api.resolve_call_review(second["review_id"], "ana.perez", dropped)

    assert unknown_member.value.status_code == 422
    assert "unknown member_id" in unknown_member.value.detail[0]
    assert dismissed["resolution"] == "dismissed"
    assert saved["resolution"] == "saved"
    assert api.pending_call_reviews() == []
