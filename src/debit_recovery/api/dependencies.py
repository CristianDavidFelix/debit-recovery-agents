"""FastAPI dependencies shared by the routes."""

from typing import Annotated

from fastapi import Depends, Request

from debit_recovery.config import Settings
from debit_recovery.service import AssistantService


def get_service(request: Request) -> AssistantService:
    service: AssistantService = request.app.state.service
    return service


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


ServiceDep = Annotated[AssistantService, Depends(get_service)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]
