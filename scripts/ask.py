"""Ask the assistant and print every step the graph takes.

Usage (PowerShell):
    uv run python scripts/ask.py "¿Cuál es el estado del socio M0001?"
    uv run python scripts/ask.py "¿Cuántos reintentos se permiten por cuota?"
    uv run python scripts/ask.py "Programa un reintento del débito de M0008"
    uv run python scripts/ask.py --thread <id> "¿y su última llamada?"   # same conversation
    uv run python scripts/ask.py --mermaid      # print the graph as a Mermaid diagram

Conversations are saved (SQLite checkpoints), so ``--thread`` continues one, and an
action waiting for approval can be reviewed later with ``scripts/review.py``.
"""

import argparse
import sys
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from debit_recovery.bootstrap import build_assistant, open_assistant_service
from debit_recovery.config import get_settings
from debit_recovery.rag import PolicyIndexMissingError
from debit_recovery.service import PendingApprovalError, TurnResult


def print_step(node: str, update: Any) -> None:
    """Print one graph step: which node ran and the interesting part of its output."""
    if node == "__interrupt__":
        print("-> human_review  paused, waiting for a reviewer (interrupt)")
        return
    print(f"-> {node}", end="")
    if isinstance(update, dict):
        if "intent" in update:
            print(f"  intent={update['intent']}", end="")
        for message in update.get("messages", []):
            if isinstance(message, AIMessage) and message.tool_calls:
                calls = ", ".join(f"{c['name']}({c['args']})" for c in message.tool_calls)
                print(f"  tool_calls: {calls}", end="")
            elif isinstance(message, ToolMessage):
                print(f"  result: {message.text[:80]}...", end="")
    print()


def print_result(result: TurnResult) -> None:
    if result.pending_approval is not None:
        print(f"\n[PENDIENTE DE APROBACIÓN] {result.pending_approval['summary']}")
        print("Para decidir (PowerShell):")
        print(f"  uv run python scripts/review.py approve {result.thread_id} --reviewer <usuario>")
        print(f"  uv run python scripts/review.py reject {result.thread_id} --reviewer <usuario>")
    else:
        print(f"\n{result.answer}")
    print(f"\n[thread: {result.thread_id}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the debit-recovery assistant.")
    parser.add_argument("question", nargs="?", help="question in Spanish")
    parser.add_argument("--thread", help="continue this conversation (default: a new one)")
    parser.add_argument("--mermaid", action="store_true", help="print the graph diagram")
    args = parser.parse_args()
    settings = get_settings()

    try:
        if args.mermaid:
            print(build_assistant(settings).get_graph().draw_mermaid())
            return
        if not args.question:
            parser.error("a question is required (or use --mermaid)")
        if not settings.database_path.exists():
            sys.exit(f"Database not found: {settings.database_path}. Run: scripts/seed_db.py")

        with open_assistant_service(settings) as service:
            mode = "DEMO (no LLM)" if settings.demo_mode else settings.llm_model
            print(f"[model: {mode}]\n")
            thread_id = args.thread or service.new_thread_id()
            print_result(service.ask(thread_id, args.question, on_step=print_step))
    except PolicyIndexMissingError as error:
        sys.exit(str(error))
    except PendingApprovalError as error:
        sys.exit(f"{error} Use scripts/review.py first.")


if __name__ == "__main__":
    main()
