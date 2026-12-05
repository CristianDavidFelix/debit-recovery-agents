"""Review actions the assistant is waiting to run (human-in-the-loop).

Usage (PowerShell):
    uv run python scripts/review.py list
    uv run python scripts/review.py approve <thread> --reviewer ana.perez
    uv run python scripts/review.py approve <thread> --reviewer eva --role supervisor
    uv run python scripts/review.py reject <thread> --reviewer luis --reason "No aceptó"
    uv run python scripts/review.py history <thread>     # audit trail of that conversation

Approving resumes the paused graph with Command(resume=...): the action runs, is
checked again against the current data, and is recorded in the audit log.
"""

import argparse
import sys
from contextlib import closing
from pathlib import Path

from pydantic import ValidationError

from debit_recovery.bootstrap import open_assistant_service
from debit_recovery.config import get_settings
from debit_recovery.db.connection import connect
from debit_recovery.graphs.assistant.state import ReviewDecision
from debit_recovery.service import AssistantService, NoPendingApprovalError


def list_pending(service: AssistantService) -> None:
    pending = service.pending_reviews()
    if not pending:
        print("No hay acciones pendientes de aprobación.")
    for item in pending:
        supervisor = "  [requiere supervisor]" if item.request["requires_supervisor"] else ""
        print(f"{item.thread_id}  ({item.requested_at}){supervisor}")
        print(f"    {item.request['summary']}")


def decide(service: AssistantService, args: argparse.Namespace) -> None:
    try:
        decision = ReviewDecision(
            decision=args.command, reviewer=args.reviewer, role=args.role, reason=args.reason
        )
    except ValidationError as error:
        sys.exit(f"Invalid review: {error}")
    try:
        result = service.review(args.thread, decision)
    except NoPendingApprovalError as error:
        sys.exit(str(error))
    print(result.answer)


def history(db_path: Path, thread_id: str) -> None:
    with closing(connect(db_path, read_only=True)) as conn:
        rows = conn.execute(
            """
            SELECT recorded_at, event, actor, action, member_id, detail
              FROM action_audit WHERE thread_id = ? ORDER BY audit_id
            """,
            (thread_id,),
        ).fetchall()
    if not rows:
        print("Sin registros de auditoría para esa conversación.")
    for row in rows:
        print(
            f"{row['recorded_at']}  {row['event']:<17} {row['actor']:<22} "
            f"{row['action']} {row['member_id']}  {row['detail']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Review pending assistant actions.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="actions waiting for approval")
    for name in ("approve", "reject"):
        command = commands.add_parser(name, help=f"{name} the action a conversation waits on")
        command.add_argument("thread", help="conversation (thread) ID")
        command.add_argument("--reviewer", required=True, help="your user name")
        command.add_argument("--role", choices=["operator", "supervisor"], default="operator")
        command.add_argument("--reason", default="", help="why (stored in the audit log)")
    audit = commands.add_parser("history", help="audit trail of a conversation")
    audit.add_argument("thread", help="conversation (thread) ID")
    args = parser.parse_args()

    settings = get_settings()
    if args.command == "history":
        history(settings.database_path, args.thread)
        return
    with open_assistant_service(settings) as service:
        if args.command == "list":
            list_pending(service)
        else:
            decide(service, args)


if __name__ == "__main__":
    main()
