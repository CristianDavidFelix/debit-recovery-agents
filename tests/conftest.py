"""Shared pytest fixtures."""

import shutil
from pathlib import Path

import pytest

from debit_recovery.db.seed import seed_database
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
