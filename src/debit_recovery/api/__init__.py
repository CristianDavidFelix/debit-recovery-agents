"""HTTP API (FastAPI). Run it with:

uv run uvicorn debit_recovery.api:create_app --factory --reload
"""

from debit_recovery.api.app import create_app

__all__ = ["create_app"]
