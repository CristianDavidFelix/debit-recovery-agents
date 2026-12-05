"""Regenerate the synthetic call transcripts and their ground-truth labels.

Usage (PowerShell):
    uv run python scripts/generate_transcripts.py

Deterministic: the output only changes if the generator code changes.
"""

from pathlib import Path

from debit_recovery.postcall.samples import write_samples

OUT_DIR = Path("data/transcripts")


def main() -> None:
    calls_path, expected_path = write_samples(OUT_DIR)
    print(f"Wrote {calls_path} and {expected_path}")


if __name__ == "__main__":
    main()
