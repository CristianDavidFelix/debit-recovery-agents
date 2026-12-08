"""Tests of API authentication, the call-completed webhook and the review queue."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from debit_recovery.api import create_app
from debit_recovery.api.signing import signed_headers
from debit_recovery.config import Settings
from debit_recovery.postcall.models import CallRecord
from debit_recovery.postcall.samples import load_calls, load_expected

SECRET = "webhook-test-secret"  # pragma: allowlist secret
API_KEY = "api-test-key"  # pragma: allowlist secret
TRANSCRIPTS = Path(__file__).resolve().parents[2] / "data" / "transcripts"
CALLS = {c.external_call_id: c for c in load_calls(TRANSCRIPTS / "calls.jsonl")}
EXPECTED = {e.external_call_id: e for e in load_expected(TRANSCRIPTS / "expected.jsonl")}


@pytest.fixture
def secured(settings: Settings) -> Iterator[TestClient]:
    """An app with an API key and a webhook secret configured."""
    settings.api_auth_key = SecretStr(API_KEY)
    settings.webhook_secret = SecretStr(SECRET)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def send(client: TestClient, call: CallRecord | bytes, **header_overrides: str) -> Any:
    body = call if isinstance(call, bytes) else call.model_dump_json().encode()
    headers = {"Content-Type": "application/json", **signed_headers(SECRET, body)}
    headers.update(header_overrides)
    return client.post("/webhooks/call-completed", content=body, headers=headers)


def auth(**extra: str) -> dict[str, str]:
    return {"X-API-Key": API_KEY, **extra}


# ----------------------------------------------------------------------------- API key
def test_protected_endpoints_need_the_api_key(secured: TestClient) -> None:
    assert secured.get("/approvals").status_code == 401
    assert secured.get("/approvals", headers={"X-API-Key": "wrong"}).status_code == 401
    assert secured.post("/chat", json={"message": "hola"}).status_code == 401
    assert secured.get("/postcall/reviews").status_code == 401
    assert secured.get("/approvals", headers=auth()).status_code == 200


def test_health_and_webhook_do_not_use_the_api_key(secured: TestClient) -> None:
    assert secured.get("/health").status_code == 200
    assert send(secured, CALLS["call-0001"]).status_code == 200  # signature instead


def test_without_a_configured_key_the_api_is_open(client: TestClient) -> None:
    assert client.get("/approvals").status_code == 200


# ----------------------------------------------------------------------------- webhook
def test_webhook_is_disabled_without_a_secret(client: TestClient) -> None:
    response = send(client, CALLS["call-0001"])

    assert response.status_code == 503


def test_signed_call_is_saved_then_a_redelivery_is_a_duplicate(secured: TestClient) -> None:
    first = send(secured, CALLS["call-0001"])
    again = send(secured, CALLS["call-0001"])

    assert first.status_code == 200
    assert first.json()["status"] == "saved"
    assert first.json()["call_id"] is not None
    assert again.json() == {**first.json(), "status": "duplicate", "call_id": None}


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Webhook-Signature": "sha256=" + "0" * 64},
        {"X-Webhook-Timestamp": "1000000000"},  # 2001: far outside the window
        {"X-Webhook-Signature": ""},
    ],
)
def test_unsigned_or_stale_calls_are_refused(secured: TestClient, headers: dict[str, str]) -> None:
    response = send(secured, CALLS["call-0001"], **headers)

    assert response.status_code == 401
    assert secured.get("/postcall/reviews", headers=auth()).json() == []


def test_signed_but_invalid_body_is_422(secured: TestClient) -> None:
    response = send(secured, b'{"external_call_id": "call-x"}')

    assert response.status_code == 422
    assert any(error["loc"] == ["member_id"] for error in response.json()["detail"])


def test_processing_failure_asks_the_sender_to_retry(
    secured: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(call: CallRecord) -> None:
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(secured.app.state.postcall, "process", fail)  # type: ignore[attr-defined]

    response = send(secured, CALLS["call-0001"])

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "60"
    assert "timed out" not in response.text


# ----------------------------------------------------------------------------- review queue
def queued(client: TestClient) -> int:
    """Send call-0002 for a member that does not exist: it goes to the review queue."""
    response = send(client, CALLS["call-0002"].model_copy(update={"member_id": "M9999"}))
    assert response.json()["status"] == "queued_for_review"
    review_id: int = response.json()["review_id"]
    return review_id


def correct_analysis(call_id: str) -> dict[str, Any]:
    expected = EXPECTED[call_id].model_dump(mode="json", exclude={"external_call_id"})
    return {"summary": "Resumen del revisor.", **expected}


def test_review_queue_lists_and_shows_masked_calls(secured: TestClient) -> None:
    review_id = queued(secured)

    [item] = secured.get("/postcall/reviews", headers=auth()).json()
    detail = secured.get(f"/postcall/reviews/{review_id}", headers=auth()).json()

    assert item == detail
    assert detail["reason"] == "invalid_input"
    assert detail["call"]["external_call_id"] == "call-0002"
    assert secured.get("/postcall/reviews/999", headers=auth()).status_code == 404


def test_unknown_member_cannot_be_saved_only_dismissed(secured: TestClient) -> None:
    review_id = queued(secured)
    body = {"reviewer": "ana.perez", "analysis": correct_analysis("call-0002")}

    resolve = secured.post(f"/postcall/reviews/{review_id}/resolve", json=body, headers=auth())
    dismiss = secured.post(
        f"/postcall/reviews/{review_id}/dismiss", json={"reviewer": "ana.perez"}, headers=auth()
    )
    again = secured.post(
        f"/postcall/reviews/{review_id}/dismiss", json={"reviewer": "ana.perez"}, headers=auth()
    )

    assert resolve.status_code == 422
    assert "unknown member_id" in resolve.json()["detail"][0]
    assert dismiss.json() == {"review_id": review_id, "resolution": "dismissed", "call_id": None}
    assert again.status_code == 409
    assert secured.get("/postcall/reviews", headers=auth()).json() == []


def test_reviewer_resolves_a_call_the_model_could_not(
    secured: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The platform sends call-0001 without its transcript: unusable, so it is queued.
    processor = secured.app.state.postcall  # type: ignore[attr-defined]
    original = processor.process

    def queue_it(call: CallRecord) -> Any:
        return original(call.model_copy(update={"transcript": []}))  # unusable input

    monkeypatch.setattr(processor, "process", queue_it)
    review_id = send(secured, CALLS["call-0001"]).json()["review_id"]
    monkeypatch.undo()
    # The reviewer works from the stored (masked) call, which here has no transcript:
    # an analysis claiming a promised amount is not grounded in it, so it is refused.
    body = {"reviewer": "ana.perez", "analysis": correct_analysis("call-0001")}
    refused = secured.post(f"/postcall/reviews/{review_id}/resolve", json=body, headers=auth())
    assert refused.status_code == 422

    body["analysis"] = {
        "summary": "Llamada sin transcripción utilizable.",
        "outcome": "dropped",
        "escalation_reason": "none",
        "needs_human_followup": False,
    }
    saved = secured.post(f"/postcall/reviews/{review_id}/resolve", json=body, headers=auth())

    assert saved.status_code == 200
    assert saved.json()["resolution"] == "saved"
    assert saved.json()["call_id"] is not None


def test_reviewer_name_is_validated(secured: TestClient) -> None:
    review_id = queued(secured)

    response = secured.post(
        f"/postcall/reviews/{review_id}/dismiss", json={"reviewer": "a b; drop"}, headers=auth()
    )

    assert response.status_code == 422
