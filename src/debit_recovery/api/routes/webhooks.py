"""Inbound webhook from the voice platform (directly, or through n8n): a call ended.

Order of checks, cheapest and safest first:
1. webhook enabled (a secret is configured), else 503;
2. signature and timestamp over the RAW body, else 401: nothing unsigned is parsed;
3. body is a valid ``CallRecord``, else 422;
4. the post-call pipeline runs (idempotent: a re-delivered call is a "duplicate").

The call is processed synchronously and the response says what happened. A failure
(LLM provider down) answers 503 so the sender retries later; retrying is safe because
processing is idempotent. See ADR 0008 for why this is not a background job.
"""

import logging

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from debit_recovery.api.dependencies import PostCallDep, SettingsDep
from debit_recovery.api.schemas import CallProcessedResponse
from debit_recovery.api.signing import (
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    InvalidSignatureError,
    verify,
)
from debit_recovery.postcall.models import CallRecord

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/webhooks", tags=["webhooks"])


@router.post(
    "/call-completed",
    responses={
        401: {"description": "Missing, invalid or expired signature."},
        422: {"description": "The body is not a valid call record."},
        503: {"description": "Webhook disabled, or processing failed: retry later."},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": CallRecord.model_json_schema()}},
        }
    },
)
async def call_completed(
    request: Request, settings: SettingsDep, processor: PostCallDep
) -> CallProcessedResponse:
    if settings.webhook_secret is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Webhook disabled.")
    body = await request.body()  # raw bytes: the signature covers exactly these
    try:
        verify(
            settings.webhook_secret.get_secret_value(),
            body,
            request.headers.get(TIMESTAMP_HEADER),
            request.headers.get(SIGNATURE_HEADER),
            tolerance_seconds=settings.webhook_tolerance_seconds,
        )
    except InvalidSignatureError as error:
        logger.warning("Rejected webhook: %s", error)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid signature.") from error
    try:
        call = CallRecord.model_validate_json(body)
    except ValidationError as error:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            error.errors(include_url=False, include_input=False),
        ) from error
    try:
        # The graph is synchronous: run it in a worker thread, not on the event loop.
        result = await run_in_threadpool(processor.process, call)
    except Exception as error:
        logger.exception("Post-call processing failed for %s", call.external_call_id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Processing failed; retry later.",
            headers={"Retry-After": "60"},
        ) from error
    return CallProcessedResponse.from_result(result)
