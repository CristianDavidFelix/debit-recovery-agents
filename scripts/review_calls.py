"""Review calls the post-call pipeline could not validate.

Usage (PowerShell):
    uv run python scripts/review_calls.py list
    uv run python scripts/review_calls.py show 3
    uv run python scripts/review_calls.py resolve 3 --reviewer ana.perez --outcome promise_to_pay `
        --amount 85 --date 2026-12-05 --summary "El socio se comprometió a pagar una parte."
    uv run python scripts/review_calls.py resolve 4 --reviewer ana.perez --outcome refused `
        --escalation vulnerability --summary "No puede pagar; perdió su empleo."
    uv run python scripts/review_calls.py dismiss 5 --reviewer ana.perez

The transcript shown is masked: the queue never stores phone, ID or account numbers.
A reviewer's analysis passes the same validation as the model's.
"""

import argparse
import sys
from contextlib import closing
from datetime import date
from decimal import Decimal

from pydantic import ValidationError

from debit_recovery.config import get_settings
from debit_recovery.db.connection import connect
from debit_recovery.postcall import repository
from debit_recovery.postcall.models import CallAnalysis
from debit_recovery.postcall.review import ReviewError, dismiss, resolve_with_analysis


def show(item: repository.QueuedCall) -> None:
    call = item.call
    print(
        f"Review {item.review_id}  [{item.status}]  {call.external_call_id}  member "
        f"{call.member_id}  {call.started_at:%Y-%m-%d %H:%M}  reason: {item.reason}"
    )
    for issue in item.issues:
        print(f"  issue: {issue}")
    if item.analysis is not None:
        print(f"  last model analysis: {item.analysis.model_dump_json()}")
    print("  transcript:")
    for turn in call.transcript:
        print(f"    {turn.role}: {turn.text}")


def analysis_from_args(args: argparse.Namespace) -> CallAnalysis:
    escalation = args.escalation
    if args.outcome == "requested_human":
        escalation = "requested_human"
    return CallAnalysis(
        summary=args.summary,
        outcome=args.outcome,
        promised_amount_usd=Decimal(args.amount) if args.amount else None,
        promised_on=date.fromisoformat(args.date) if args.date else None,
        escalation_reason=escalation,
        needs_human_followup=escalation != "none",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Review queued post-call analyses.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="calls waiting for review")
    show_cmd = commands.add_parser("show", help="issues and masked transcript of one review")
    show_cmd.add_argument("review_id", type=int)
    resolve = commands.add_parser("resolve", help="save a corrected analysis")
    resolve.add_argument("review_id", type=int)
    resolve.add_argument("--reviewer", required=True)
    resolve.add_argument(
        "--outcome",
        required=True,
        choices=[
            "promise_to_pay",
            "refused",
            "wrong_number",
            "requested_human",
            "dropped",
            "no_answer",
        ],
    )
    resolve.add_argument("--amount", help="promised amount in USD (promise_to_pay only)")
    resolve.add_argument("--date", help="promised date YYYY-MM-DD (promise_to_pay only)")
    resolve.add_argument(
        "--escalation",
        default="none",
        choices=["none", "requested_human", "disputes_debt", "vulnerability", "legal_action"],
    )
    resolve.add_argument("--summary", required=True)
    dismiss_cmd = commands.add_parser("dismiss", help="close without saving anything")
    dismiss_cmd.add_argument("review_id", type=int)
    dismiss_cmd.add_argument("--reviewer", required=True)
    args = parser.parse_args()

    with closing(connect(get_settings().database_path)) as conn:
        try:
            if args.command == "list":
                pending = repository.pending_reviews(conn)
                if not pending:
                    print("No hay llamadas pendientes de revisión.")
                for item in pending:
                    print(
                        f"{item.review_id:>4}  {item.call.external_call_id}  "
                        f"{item.call.member_id}  {item.reason}  {'; '.join(item.issues)}"
                    )
            elif args.command == "show":
                found = repository.get_review(conn, args.review_id)
                if found is None:
                    sys.exit(f"Review {args.review_id} does not exist.")
                show(found)
            elif args.command == "resolve":
                call_id = resolve_with_analysis(
                    conn, args.review_id, analysis_from_args(args), args.reviewer
                )
                print(f"Guardada como llamada {call_id}; revisión {args.review_id} cerrada.")
            else:
                dismiss(conn, args.review_id, args.reviewer)
                print(f"Revisión {args.review_id} descartada.")
        except (ReviewError, ValidationError, ValueError) as error:
            sys.exit(f"No se aplicó la revisión: {error}")


if __name__ == "__main__":
    main()
