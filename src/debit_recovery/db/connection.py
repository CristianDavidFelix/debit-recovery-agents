"""SQLite connection helpers.

Every part of the app opens the database through ``connect`` so that the same
safety settings (foreign keys, row access by column name) apply everywhere.
"""

import sqlite3
from importlib.resources import files
from pathlib import Path


def connect(db_path: Path) -> sqlite3.Connection:
    """Open a connection with foreign keys enforced and rows addressable by name."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # row["member_id"] instead of row[0]
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite leaves them OFF by default
    return conn


def load_schema() -> str:
    """Return the DDL shipped inside the package (``schema.sql``)."""
    return files("debit_recovery.db").joinpath("schema.sql").read_text(encoding="utf-8")
