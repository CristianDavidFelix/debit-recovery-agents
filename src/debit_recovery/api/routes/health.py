"""Liveness and readiness: is the process up and can it read its database?"""

import sqlite3
from contextlib import closing

from fastapi import APIRouter, Response, status

from debit_recovery.api.dependencies import SettingsDep
from debit_recovery.api.schemas import HealthResponse
from debit_recovery.db.connection import connect

router = APIRouter(tags=["health"])


@router.get("/health")
def health(settings: SettingsDep, response: Response) -> HealthResponse:
    try:
        with closing(connect(settings.database_path, read_only=True)) as conn:
            conn.execute("SELECT 1 FROM members LIMIT 1").fetchone()
        database = True
    except sqlite3.Error:
        database = False
    if not database:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if database else "degraded",
        mode="demo" if settings.demo_mode else "llm",
        model=None if settings.demo_mode else settings.llm_model,
        database=database,
    )
