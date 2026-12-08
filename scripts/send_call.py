"""Send one synthetic call to the webhook, signed like the voice platform (or n8n) would.

Usage (PowerShell), with the API running and WEBHOOK_SECRET set in .env:
    uv run python scripts/send_call.py call-0001
    uv run python scripts/send_call.py call-0001          # again: "duplicate"
    uv run python scripts/send_call.py call-0002 --url http://127.0.0.1:8000/webhooks/call-completed
"""

import argparse
import sys
from pathlib import Path

import httpx

from debit_recovery.api.signing import signed_headers
from debit_recovery.config import get_settings
from debit_recovery.postcall.samples import load_calls

DEFAULT_URL = "http://127.0.0.1:8000/webhooks/call-completed"
DEFAULT_CALLS = Path("data/transcripts/calls.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a signed call-completed webhook.")
    parser.add_argument("call_id", help="external_call_id in the calls file, e.g. call-0001")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--calls", type=Path, default=DEFAULT_CALLS)
    args = parser.parse_args()

    secret = get_settings().webhook_secret
    if secret is None:
        sys.exit("WEBHOOK_SECRET is not set in .env (the API needs the same value).")
    calls = {call.external_call_id: call for call in load_calls(args.calls)}
    if args.call_id not in calls:
        sys.exit(f"{args.call_id} is not in {args.calls}")

    body = calls[args.call_id].model_dump_json().encode()
    headers = {"Content-Type": "application/json"}
    headers.update(signed_headers(secret.get_secret_value(), body))
    response = httpx.post(args.url, content=body, headers=headers, timeout=120)
    print(response.status_code, response.text)
    if response.is_error:
        sys.exit(1)


if __name__ == "__main__":
    main()
