"""Create the synthetic database and the policy index if they are missing.

Safe to run on every start: existing data is left as it is (the Docker image runs it
before the API). To rebuild on purpose, use seed_db.py / ingest_policies.py.

Usage (PowerShell):
    uv run python scripts/prepare_data.py
"""

from debit_recovery.bootstrap import prepare_data
from debit_recovery.config import get_settings


def main() -> None:
    done = prepare_data(get_settings())
    print("\n".join(done) if done else "Data already prepared: nothing to do.")


if __name__ == "__main__":
    main()
