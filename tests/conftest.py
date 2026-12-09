"""Shared pytest fixtures."""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from debit_recovery.api import create_app
from debit_recovery.config import Settings
from debit_recovery.db.seed import REFERENCE_DATE, seed_database
from debit_recovery.llm import DemoEmbeddings
from debit_recovery.rag import build_policy_index

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICIES_DIR = REPO_ROOT / "data" / "policies"


@pytest.fixture(scope="session")
def seeded_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A synthetic database built once per test run (seed=42).

    Tests must treat it as read-only; a test that writes should build its own copy.
    """
    path = tmp_path_factory.mktemp("db") / "test.db"
    seed_database(path)
    return path


@pytest.fixture
def writable_db_path(seeded_db_path: Path, tmp_path: Path) -> Path:
    """A private copy of the synthetic database for tests that write to it."""
    path = tmp_path / "writable.db"
    shutil.copyfile(seeded_db_path, path)
    return path


@pytest.fixture(scope="session")
def policies_dir() -> Path:
    """The real (fictional) policy documents shipped in the repository."""
    return POLICIES_DIR


@pytest.fixture(scope="session")
def policy_index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Chroma directory with the real policy documents indexed using demo embeddings."""
    chroma_dir = tmp_path_factory.mktemp("chroma")
    build_policy_index(POLICIES_DIR, chroma_dir, DemoEmbeddings(), "demo")
    return chroma_dir


# ----------------------------------------------------------------------------- API app
_APP_ENV = (
    "DEMO_MODE", "DATABASE_PATH", "CHECKPOINT_DB_PATH", "CHROMA_DIR", "AS_OF_DATE",
    "API_AUTH_KEY", "WEBHOOK_SECRET", "WEBHOOK_TOLERANCE_SECONDS", "API_URL",
    "LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT",
)  # fmt: skip


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore app variables set in the developer's shell."""
    for name in _APP_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(
    clean_env: None, writable_db_path: Path, policy_index_dir: Path, tmp_path: Path
) -> Settings:
    """Settings of an isolated app: its own database, policy index and checkpoints."""
    return Settings(
        _env_file=None,
        database_path=writable_db_path,
        checkpoint_db_path=tmp_path / "checkpoints.db",
        chroma_dir=policy_index_dir,
        as_of_date=REFERENCE_DATE,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    """The API in memory; ``with`` runs its lifespan (startup/shutdown)."""
    with TestClient(create_app(settings)) as test_client:
        yield test_client
