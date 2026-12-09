"""Tests for the composition root."""

from contextlib import closing
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage

from debit_recovery.bootstrap import build_assistant, open_policy_retriever, prepare_data
from debit_recovery.config import Settings
from debit_recovery.context import AppContext
from debit_recovery.db.connection import connect
from debit_recovery.db.seed import REFERENCE_DATE
from debit_recovery.rag import PolicyIndexMissingError


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DEMO_MODE", "CHROMA_DIR", "RAG_TOP_K", "RAG_MIN_RELEVANCE"):
        monkeypatch.delenv(name, raising=False)


def test_build_assistant_answers_a_policy_question(
    policy_index_dir: Path, seeded_db_path: Path
) -> None:
    graph = build_assistant(Settings(_env_file=None, chroma_dir=policy_index_dir))

    result = graph.invoke(
        {"messages": [HumanMessage("¿Cuántos reintentos se permiten por cuota?")]},
        context=AppContext(db_path=seeded_db_path, as_of=REFERENCE_DATE),
    )

    assert result["citations"]


def test_settings_reach_the_retriever(policy_index_dir: Path) -> None:
    settings = Settings(_env_file=None, chroma_dir=policy_index_dir, rag_top_k=1)

    chunks = open_policy_retriever(settings).search("¿Cuántos reintentos se permiten por cuota?")

    assert len(chunks) == 1


def test_missing_index_explains_how_to_build_it(tmp_path: Path) -> None:
    with pytest.raises(PolicyIndexMissingError, match=r"ingest_policies\.py"):
        build_assistant(Settings(_env_file=None, chroma_dir=tmp_path))


def test_prepare_data_creates_what_is_missing_and_then_nothing(
    clean_env: None, tmp_path: Path
) -> None:
    settings = Settings(
        _env_file=None,
        database_path=tmp_path / "var" / "app.db",
        chroma_dir=tmp_path / "var" / "chroma",
    )

    first = prepare_data(settings)
    database_written = settings.database_path.stat().st_mtime_ns
    second = prepare_data(settings)

    assert [step.split()[0] for step in first] == ["seeded", "indexed"]
    assert second == []
    assert settings.database_path.stat().st_mtime_ns == database_written
    with closing(connect(settings.database_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM members").fetchone()[0] == 60
