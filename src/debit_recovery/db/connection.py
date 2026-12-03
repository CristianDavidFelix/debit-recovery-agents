"""SQLite connection helpers.

Every part of the app opens the database through ``connect`` so that the same
safety settings (foreign keys, row access by column name) apply everywhere.
"""

import sqlite3
from importlib.resources import files
from pathlib import Path


def connect(db_path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a connection with foreign keys enforced and rows addressable by name.

    ``read_only=True`` opens the file in SQLite's ``mode=ro``: any INSERT/UPDATE/DELETE
    fails at the database level, whatever the calling code does. Query tools use it.
    """
    if read_only:
        if not db_path.exists():  # mode=ro would fail with a less helpful message
            raise FileNotFoundError(
                f"Database not found: {db_path}. Run: uv run python scripts/seed_db.py"
            )
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # row["member_id"] instead of row[0]
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite leaves them OFF by default
    return conn


def load_schema() -> str:
    """Return the DDL shipped inside the package (``schema.sql``)."""
    return files("debit_recovery.db").joinpath("schema.sql").read_text(encoding="utf-8")
