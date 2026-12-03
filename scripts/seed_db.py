"""Create (or recreate) the synthetic SQLite database.

Usage (PowerShell):
    uv run python scripts/seed_db.py
    uv run python scripts/seed_db.py --members 200 --seed 7 --path data/big.db
"""

import argparse
from pathlib import Path

from debit_recovery.config import get_settings
from debit_recovery.db.seed import DEFAULT_SEED, seed_database


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--path",
        type=Path,
        default=get_settings().database_path,
        help="SQLite file to (re)create (default: DATABASE_PATH from settings)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument("--members", type=int, default=60, help="number of members")
    args = parser.parse_args()

    counts = seed_database(args.path, seed=args.seed, n_members=args.members)

    print(f"Database written to {args.path} (seed={args.seed})")
    for table, rows in counts.items():
        print(f"  {table:<20} {rows:>5} rows")


if __name__ == "__main__":
    main()
