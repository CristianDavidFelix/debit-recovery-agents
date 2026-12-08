"""FastAPI dependencies shared by the routes."""

import hmac
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from debit_recovery.config import Settings
from debit_recovery.postcall.processor import PostCallProcessor
from debit_recovery.service import AssistantService


def get_service(request: Request) -> AssistantService:
    service: AssistantService = request.app.state.service
    return service


def get_postcall(request: Request) -> PostCallProcessor:
    processor: PostCallProcessor = request.app.state.postcall
    return processor


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


ServiceDep = Annotated[AssistantService, Depends(get_service)]
PostCallDep = Annotated[PostCallProcessor, Depends(get_postcall)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]

# auto_error=False: a missing header is handled below, so an unset API_AUTH_KEY can allow it.
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    settings: SettingsDep, key: Annotated[str | None, Security(_api_key_header)]
) -> None:
    """Reject the request unless it carries the configured API key.

    The key authenticates a CLIENT (the UI, n8n), not a person: who approved an
    action still comes from the request body. Per-user identity (OIDC/SSO) is out of
    scope for this demo.
    """
    if settings.api_auth_key is None:
        return  # open API; create_app logs a warning
    expected = settings.api_auth_key.get_secret_value()
    if key is None or not hmac.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Missing or invalid API key.",
            headers={"WWW-Authenticate": "APIKey"},
        )
