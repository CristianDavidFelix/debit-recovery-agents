"""Tests for the application service with persistent (SQLite) checkpoints."""

from pathlib import Path
from typing import Any

import pytest

from debit_recovery.bootstrap import open_assistant_service
from debit_recovery.config import Settings
from debit_recovery.db.seed import REFERENCE_DATE
from debit_recovery.graphs.assistant.state import ReviewDecision
from debit_recovery.service import NoPendingApprovalError, PendingApprovalError

APPROVE = ReviewDecision(decision="approve", reviewer="ana.perez", reason="Confirmado")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DEMO_MODE", "DATABASE_PATH", "CHECKPOINT_DB_PATH", "CHROMA_DIR", "AS_OF_DATE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(writable_db_path: Path, policy_index_dir: Path, tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_path=writable_db_path,
        checkpoint_db_path=tmp_path / "checkpoints" / "checkpoints.db",
        chroma_dir=policy_index_dir,
        as_of_date=REFERENCE_DATE,
    )


def test_answer_with_intent_and_citations(settings: Settings) -> None:
    with open_assistant_service(settings) as service:
        result = service.ask("t1", "¿Cuántos reintentos se permiten por cuota?")

    assert result.intent == "consulta_politica"
    assert result.citations == ["reintentos-debito.md > Número máximo de reintentos"]
    assert result.answer is not None
    assert result.pending_approval is None


def test_steps_are_reported_to_the_callback(settings: Settings) -> None:
    steps: list[str] = []

    def on_step(node: str, update: Any) -> None:
        steps.append(node)

    with open_assistant_service(settings) as service:
        service.ask("t1", "¿Cuál es el estado del socio M0001?", on_step=on_step)

    assert steps == ["router", "data_agent", "data_tools", "data_agent"]


def test_pending_approval_survives_a_restart(settings: Settings) -> None:
    with open_assistant_service(settings) as service:
        first = service.ask("t1", "Programa un reintento del débito de M0008")
    assert first.answer is None
    assert first.pending_approval is not None

    # A new service, a new connection: as if the process had been restarted.
    with open_assistant_service(settings) as service:
        [pending] = service.pending_reviews()
        result = service.review("t1", APPROVE)

    assert pending.thread_id == "t1"
    assert pending.request["action"] == "schedule_debit_retry"
    assert result.answer is not None
    assert "Aprobado por operator:ana.perez" in result.answer


def test_new_message_is_refused_while_an_action_waits(settings: Settings) -> None:
    with open_assistant_service(settings) as service:
        service.ask("t1", "Programa un reintento del débito de M0008")

        with pytest.raises(PendingApprovalError):
            service.ask("t1", "¿Cuál es el estado del socio M0008?")


def test_review_without_pending_action_is_refused(settings: Settings) -> None:
    with open_assistant_service(settings) as service:
        service.ask("t1", "¿Cuál es el estado del socio M0001?")

        with pytest.raises(NoPendingApprovalError):
            service.review("t1", APPROVE)


def test_decided_requests_leave_the_pending_list(settings: Settings) -> None:
    with open_assistant_service(settings) as service:
        service.ask("a", "Programa un reintento del débito de M0008")
        service.ask("b", "Crea un acuerdo de pago para M0018")
        service.review("a", ReviewDecision(decision="reject", reviewer="luis"))

        pending = service.pending_reviews()

    assert [p.thread_id for p in pending] == ["b"]


def test_new_thread_ids_are_unique() -> None:
    from debit_recovery.service import AssistantService

    assert AssistantService.new_thread_id() != AssistantService.new_thread_id()
