"""Tests of the HTTP API (demo model, real SQLite checkpoints, no network)."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from debit_recovery.api import create_app
from debit_recovery.config import Settings
from debit_recovery.db.seed import REFERENCE_DATE

APPROVE = {"decision": "approve", "reviewer": "ana.perez", "reason": "Confirmó fondos"}
RETRY_M0008 = "Programa un reintento del débito de M0008"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DEMO_MODE", "DATABASE_PATH", "CHECKPOINT_DB_PATH", "CHROMA_DIR", "AS_OF_DATE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(writable_db_path: Path, policy_index_dir: Path, tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_path=writable_db_path,
        checkpoint_db_path=tmp_path / "checkpoints.db",
        chroma_dir=policy_index_dir,
        as_of_date=REFERENCE_DATE,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:  # `with` runs the lifespan
        yield test_client


def sse_events(text: str) -> list[tuple[str, Any]]:
    """Parse a text/event-stream body into (event, data) pairs."""
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


def chat(client: TestClient, message: str, thread_id: str | None = None) -> list[Any]:
    body = {"message": message, **({"thread_id": thread_id} if thread_id else {})}
    response = client.post("/chat", json=body)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return sse_events(response.text)


# ----------------------------------------------------------------------------- health
def test_health_reports_mode_and_database(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "mode": "demo", "model": None, "database": True}


def test_health_is_degraded_without_a_readable_database(
    client: TestClient, settings: Settings
) -> None:
    settings.database_path.write_bytes(b"not a database")

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["database"] is False


def test_app_does_not_start_without_a_database(settings: Settings, tmp_path: Path) -> None:
    settings.database_path = tmp_path / "missing.db"

    with pytest.raises(RuntimeError, match="seed_db"), TestClient(create_app(settings)):
        pass


# ----------------------------------------------------------------------------- chat
def test_chat_streams_thread_steps_and_answer(client: TestClient) -> None:
    events = chat(client, "¿Cuál es el estado del socio M0001?")

    names = [name for name, _ in events]
    assert names == ["thread", "step", "step", "step", "step", "answer"]
    assert [data["node"] for name, data in events if name == "step"] == [
        "router", "data_agent", "data_tools", "data_agent",
    ]  # fmt: skip
    assert events[2][1]["tool_calls"] == ["get_member_status"]
    answer = events[-1][1]
    assert answer["status"] == "answered"
    assert answer["thread_id"] == events[0][1]["thread_id"]
    assert answer["answer"]


def test_steps_never_carry_tool_results(client: TestClient) -> None:
    events = chat(client, "¿Cuál es el estado del socio M0001?")

    for name, data in events:
        if name == "step":
            assert set(data) == {"node", "intent", "tool_calls", "waiting_for_review"}


def test_policy_answer_has_citations(client: TestClient) -> None:
    *_, (name, answer) = chat(client, "¿Cuántos reintentos se permiten por cuota?")

    assert name == "answer"
    assert answer["citations"] == ["reintentos-debito.md > Número máximo de reintentos"]


def test_thread_id_continues_a_conversation(client: TestClient) -> None:
    chat(client, "¿Cuál es el estado del socio M0001?", thread_id="conv-1")
    events = chat(client, "¿Cuál es el estado del socio M0002?", thread_id="conv-1")

    assert events[0] == ("thread", {"thread_id": "conv-1"})


@pytest.mark.parametrize("body", [{"message": ""}, {"message": "hola", "thread_id": "bad id!"}, {}])
def test_invalid_chat_request_is_rejected_before_streaming(
    client: TestClient, body: dict[str, Any]
) -> None:
    assert client.post("/chat", json=body).status_code == 422


def test_failure_mid_turn_is_reported_as_an_error_event(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = client.app.state.service  # type: ignore[attr-defined]

    def broken_stream(thread_id: str, text: str) -> Iterator[Any]:
        raise TimeoutError("provider timed out")
        yield  # pragma: no cover

    monkeypatch.setattr(service, "ask_stream", lambda t, m: broken_stream(t, m))

    events = chat(client, "hola")

    assert [name for name, _ in events] == ["thread", "error"]
    assert "timed out" not in events[-1][1]["message"]  # no internal details leak


# ----------------------------------------------------------------------------- approvals
def test_action_pauses_and_is_approved_over_http(client: TestClient) -> None:
    events = chat(client, RETRY_M0008, thread_id="t-retry")
    name, paused = events[-1]
    assert name == "approval_required"
    assert ("step", {"node": "human_review", "intent": None, "tool_calls": [],
                     "waiting_for_review": True}) in events  # fmt: skip
    assert paused["approval_request"]["action"] == "schedule_debit_retry"

    [pending] = client.get("/approvals").json()
    assert pending["thread_id"] == "t-retry"
    assert client.get("/threads/t-retry/approval").json()["action"] == "schedule_debit_retry"

    response = client.post("/threads/t-retry/approval", json=APPROVE)

    assert response.status_code == 200
    assert response.json()["status"] == "answered"
    assert "Aprobado por operator:ana.perez" in response.json()["answer"]
    assert client.get("/approvals").json() == []
    assert client.get("/threads/t-retry/approval").status_code == 404


def test_chat_is_refused_while_an_action_waits(client: TestClient) -> None:
    chat(client, RETRY_M0008, thread_id="t-busy")

    response = client.post("/chat", json={"message": "hola", "thread_id": "t-busy"})

    assert response.status_code == 409
    assert "/threads/t-busy/approval" in response.json()["detail"]


def test_review_without_pending_action_is_a_conflict(client: TestClient) -> None:
    assert client.post("/threads/nothing/approval", json=APPROVE).status_code == 409


def test_invalid_decision_is_rejected(client: TestClient) -> None:
    chat(client, RETRY_M0008, thread_id="t-bad")

    response = client.post("/threads/t-bad/approval", json={**APPROVE, "decision": "maybe"})

    assert response.status_code == 422
    assert client.get("/threads/t-bad/approval").status_code == 200  # still pending
