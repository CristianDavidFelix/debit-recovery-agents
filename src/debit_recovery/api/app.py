"""Application factory: builds the FastAPI app around one ``AssistantService``.

The service (graph + SQLite checkpointer) is opened once at startup in the lifespan
and closed at shutdown. Routes get it through a dependency, never a global, so tests
create an app with their own settings.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from debit_recovery.api.dependencies import require_api_key
from debit_recovery.api.routes import approvals, chat, health, postcall, webhooks
from debit_recovery.bootstrap import build_postcall_processor, open_assistant_service
from debit_recovery.config import Settings, get_settings
from debit_recovery.observability import configure_observability

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_observability(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Fail at startup, with a clear message, rather than on the first request.
        if not settings.database_path.exists():
            raise RuntimeError(
                f"Database not found: {settings.database_path}. Run: scripts/seed_db.py"
            )
        with open_assistant_service(settings) as service:
            app.state.settings = settings
            app.state.service = service
            app.state.postcall = build_postcall_processor(settings)
            if settings.api_auth_key is None:
                logger.warning(
                    "API_AUTH_KEY is not set: the API is open. Use it on localhost only."
                )
            if settings.webhook_secret is None:
                logger.info("WEBHOOK_SECRET is not set: /webhooks/call-completed is disabled.")
            logger.info(
                "API ready (model: %s)", "DEMO" if settings.demo_mode else settings.llm_model
            )
            yield

    app = FastAPI(
        title="Debit Recovery Agents API",
        version="0.1.0",
        summary="Collections assistant with policy RAG and human approval of actions. "
        "Synthetic data only.",
        lifespan=lifespan,
    )
    # /health is public (load balancers, Docker); the webhook has its own signature
    # check; everything else needs the API key.
    protected = [Depends(require_api_key)]
    app.include_router(health.router)
    app.include_router(webhooks.router)
    app.include_router(chat.router, dependencies=protected)
    app.include_router(approvals.router, dependencies=protected)
    app.include_router(postcall.router, dependencies=protected)
    return app
