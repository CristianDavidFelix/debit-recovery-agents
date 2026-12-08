"""Evaluation cases (``data/evals/*.jsonl``) as typed models."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from debit_recovery.graphs.assistant.state import Intent

EVALS_DIR = Path("data/evals")


class RouterCase(BaseModel):
    question: str
    expected_intent: Intent


class PolicyCase(BaseModel):
    question: str
    expected_citation: str | None  # None: no policy covers it, the answer is "not found"


class AssistantCase(BaseModel):
    question: str
    expected_intent: Intent
    expected_tool: str
    expected_args: dict[str, Any]  # must match; extra arguments (defaults) are allowed


def load_cases[Case: BaseModel](path: Path, model: type[Case]) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]
