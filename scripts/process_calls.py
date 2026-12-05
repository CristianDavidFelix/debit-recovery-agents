"""Run the post-call pipeline over a file of finished calls (one JSON object per line).

Usage (PowerShell):
    uv run python scripts/process_calls.py                       # the 24 synthetic calls
    uv run python scripts/process_calls.py path\\to\\calls.jsonl

Safe to run again: calls already saved or waiting for review are skipped as
duplicates without calling the model. Exit code 1 if any call failed.
"""

import argparse
import logging
import sys
from pathlib import Path

from debit_recovery.bootstrap import build_postcall_processor
from debit_recovery.config import get_settings
from debit_recovery.postcall.processor import ProcessResult
from debit_recovery.postcall.samples import load_calls

DEFAULT_CALLS = Path("data/transcripts/calls.jsonl")


def print_result(result: ProcessResult) -> None:
    detail = ""
    if result.status == "saved":
        detail = f"call_id={result.call_id}"
    elif result.status == "queued_for_review":
        detail = f"review_id={result.review_id}  {'; '.join(result.issues)}"
    elif result.status == "error":
        detail = result.error or ""
    attempts = f"{result.attempts} LLM" if result.attempts else "no LLM"
    print(f"{result.external_call_id}  {result.status:<18} ({attempts})  {detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse finished collection calls.")
    parser.add_argument("calls", nargs="?", type=Path, default=DEFAULT_CALLS)
    args = parser.parse_args()
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")

    if not settings.database_path.exists():
        sys.exit(f"Database not found: {settings.database_path}. Run: scripts/seed_db.py")
    calls = load_calls(args.calls)
    mode = "DEMO (no LLM)" if settings.demo_mode else settings.llm_model
    print(f"[model: {mode}] processing {len(calls)} calls from {args.calls}\n")

    summary = build_postcall_processor(settings).process_batch(calls, on_result=print_result)

    counts = ", ".join(f"{status}: {n}" for status, n in sorted(summary.counts.items()))
    print(f"\n{counts}  |  extraction calls: {summary.llm_calls}")
    if summary.counts["error"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
