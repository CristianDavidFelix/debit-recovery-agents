"""Ask the assistant graph one question and print every step it takes.

Usage (PowerShell):
    uv run python scripts/ask.py "¿Cuál es el estado del socio M0001?"
    uv run python scripts/ask.py "¿Qué débitos le fallaron a M0003 en los últimos 6 meses?"
    uv run python scripts/ask.py "¿Cuántos reintentos se permiten por cuota?"
    uv run python scripts/ask.py --mermaid      # print the graph as a Mermaid diagram
"""

import argparse
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from debit_recovery.bootstrap import build_assistant
from debit_recovery.config import get_settings
from debit_recovery.context import AppContext
from debit_recovery.rag import PolicyIndexMissingError


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the debit-recovery assistant.")
    parser.add_argument("question", nargs="?", help="question in Spanish")
    parser.add_argument("--mermaid", action="store_true", help="print the graph diagram")
    args = parser.parse_args()

    settings = get_settings()
    try:
        graph = build_assistant(settings)
    except PolicyIndexMissingError as error:
        sys.exit(str(error))

    if args.mermaid:
        print(graph.get_graph().draw_mermaid())
        return
    if not args.question:
        parser.error("a question is required (or use --mermaid)")

    context = AppContext.from_settings(settings)
    if not context.db_path.exists():
        sys.exit(f"Database not found at {context.db_path}. Run: uv run python scripts/seed_db.py")

    mode = (
        "DEMO (no LLM)" if settings.demo_mode else f"{settings.llm_provider}:{settings.llm_model}"
    )
    print(f"[model: {mode} | as of: {context.as_of}]\n")

    # stream_mode="updates" yields {node_name: what_that_node_returned} after each step.
    answer = ""
    for step in graph.stream(
        {"messages": [HumanMessage(args.question)]}, context=context, stream_mode="updates"
    ):
        for node, update in step.items():
            if node == "__interrupt__":  # the graph paused for a human (human_review)
                request = update[0].value
                answer = (
                    f"[PENDIENTE DE APROBACIÓN] {request['summary']}\n"
                    "Esta demo de una sola pregunta no guarda la conversación, así que no se "
                    "puede aprobar desde aquí."
                )
                print("-> human_review  paused (interrupt)")
                continue
            print(f"-> {node}", end="")
            if "intent" in update:
                print(f"  intent={update['intent']}", end="")
            for message in update.get("messages", []):
                if isinstance(message, AIMessage) and message.tool_calls:
                    calls = ", ".join(f"{c['name']}({c['args']})" for c in message.tool_calls)
                    print(f"  tool_calls: {calls}", end="")
                elif isinstance(message, ToolMessage):
                    print(f"  result: {message.text[:80]}...", end="")
                elif isinstance(message, AIMessage):
                    answer = message.text
            print()

    print(f"\n{answer}")


if __name__ == "__main__":
    main()
