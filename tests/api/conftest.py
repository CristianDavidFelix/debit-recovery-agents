"""Fixtures of the API tests: an app with its own database, index and checkpoints."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from debit_recovery.api import create_app
from debit_recovery.config import Settings
from debit_recovery.db.seed import REFERENCE_DATE

_ENV = (
    "DEMO_MODE", "DATABASE_PATH", "CHECKPOINT_DB_PATH", "CHROMA_DIR", "AS_OF_DATE",
    "API_AUTH_KEY", "WEBHOOK_SECRET", "WEBHOOK_TOLERANCE_SECONDS",
)  # fmt: skip


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV:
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
