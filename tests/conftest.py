"""Shared pytest fixtures."""

from pathlib import Path

import pytest

from debit_recovery.db.seed import seed_database


@pytest.fixture(scope="session")
def seeded_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A synthetic database built once per test run (seed=42).

    Tests must treat it as read-only; a test that writes should build its own copy.
    """
    path = tmp_path_factory.mktemp("db") / "test.db"
    seed_database(path)
    return path
