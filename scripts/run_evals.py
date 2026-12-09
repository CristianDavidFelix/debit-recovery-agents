"""Run the evaluation suites and write a report.

Usage (PowerShell):
    uv run python scripts/run_evals.py                          # all suites
    uv run python scripts/run_evals.py --suite router --limit 3 # quick check
    uv run python scripts/run_evals.py --yes                    # real model: confirm

With a real model (DEMO_MODE=false) it shows the maximum number of requests first and
runs only with --yes. Requests are throttled to LLM_REQUESTS_PER_MINUTE.
Reports go to data/eval_runs/ (git-ignored).
"""

import argparse
import io
import sys
from pathlib import Path

from debit_recovery.config import get_settings
from debit_recovery.evals.runner import SUITES, plan, run_evals, to_markdown, write_report
from debit_recovery.observability import configure_observability
from debit_recovery.rag import PolicyIndexMissingError


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evaluation suites.")
    parser.add_argument("--suite", action="append", choices=SUITES, help="repeatable; default all")
    parser.add_argument("--limit", type=int, help="only the first N cases of each suite")
    parser.add_argument("--yes", action="store_true", help="confirm a run with a real model")
    parser.add_argument("--out", type=Path, default=Path("data/eval_runs"))
    args = parser.parse_args()
    # The report has non-ASCII text; the Windows console default (cp1252) can't print it.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    configure_observability(settings)  # one log line per model call: shows progress

    run_plan = plan(tuple(args.suite or SUITES), args.limit)
    sizes = ", ".join(f"{name} {len(cases)}" for name, cases in run_plan.cases.items())
    model = "DEMO (no LLM)" if settings.demo_mode else f"{settings.llm_model}"
    print(f"[model: {model}] cases: {sizes}")
    if not settings.demo_mode:
        minutes = run_plan.max_requests / settings.llm_requests_per_minute
        print(
            f"At most {run_plan.max_requests} model requests "
            f"(~{minutes:.0f} min at {settings.llm_requests_per_minute:g}/min)."
        )
        if not args.yes:
            sys.exit("Real model: add --yes to run.")

    try:
        run = run_evals(settings, run_plan)
    except PolicyIndexMissingError as error:
        sys.exit(f"{error}")
    json_path, md_path = write_report(run, args.out)
    print(to_markdown(run))
    print(f"Report: {md_path}\nData:   {json_path}")


if __name__ == "__main__":
    main()
