"""Per-run context shared by graph nodes and tools.

LangGraph passes this object at invoke time (``graph.invoke(..., context=ctx)``).
Tools read it through ``ToolRuntime``; the LLM never sees it, so the model cannot
choose which database to open or change what "today" means.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from debit_recovery.config import Settings


@dataclass(frozen=True)
class AppContext:
    """Dependencies of one graph run."""

    db_path: Path
    as_of: date  # "today" for date windows; injectable so tests and evals are reproducible

    @classmethod
    def from_settings(cls, settings: Settings) -> "AppContext":
        return cls(
            db_path=settings.database_path,
            as_of=settings.as_of_date or date.today(),
        )
