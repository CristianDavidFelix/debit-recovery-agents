"""Review queue of the post-call pipeline: calls whose analysis could not be
validated (ADR 0007). The transcript returned is masked."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status

from debit_recovery.api.dependencies import SettingsDep
from debit_recovery.api.schemas import (
    DismissRequest,
    QueuedCallResponse,
    ResolvedResponse,
    ResolveRequest,
)
from debit_recovery.db.connection import connect
from debit_recovery.postcall import repository
from debit_recovery.postcall.review import ReviewError, dismiss, resolve_with_analysis

router = APIRouter(prefix="/postcall/reviews", tags=["post-call review"])

_STATUS = {
    "not_found": status.HTTP_404_NOT_FOUND,
    "already_resolved": status.HTTP_409_CONFLICT,
    "invalid": status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def get_db(settings: SettingsDep) -> Iterator[sqlite3.Connection]:
    """One connection per request, closed when the response is sent."""
    with closing(connect(settings.database_path)) as conn:
        yield conn


DbDep = Annotated[sqlite3.Connection, Depends(get_db)]
ReviewId = Annotated[int, Path(ge=1)]


def _http_error(error: ReviewError) -> HTTPException:
    return HTTPException(_STATUS[error.kind], error.issues)


@router.get("")
def list_reviews(conn: DbDep) -> list[QueuedCallResponse]:
    return [QueuedCallResponse.from_queued(item) for item in repository.pending_reviews(conn)]


@router.get("/{review_id}", responses={404: {"description": "No such review."}})
def get_review(review_id: ReviewId, conn: DbDep) -> QueuedCallResponse:
    item = repository.get_review(conn, review_id)
    if item is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Review {review_id} does not exist.")
    return QueuedCallResponse.from_queued(item)


@router.post(
    "/{review_id}/resolve",
    responses={
        404: {"description": "No such review."},
        409: {"description": "Already resolved."},
        422: {"description": "The analysis fails validation."},
    },
)
def resolve(review_id: ReviewId, body: ResolveRequest, conn: DbDep) -> ResolvedResponse:
    """Save the reviewer's analysis; it passes the same checks as the model's."""
    try:
        call_id = resolve_with_analysis(conn, review_id, body.analysis, body.reviewer)
    except ReviewError as error:
        raise _http_error(error) from error
    return ResolvedResponse(review_id=review_id, resolution="saved", call_id=call_id)


@router.post(
    "/{review_id}/dismiss",
    responses={404: {"description": "No such review."}, 409: {"description": "Already resolved."}},
)
def dismiss_review(review_id: ReviewId, body: DismissRequest, conn: DbDep) -> ResolvedResponse:
    try:
        dismiss(conn, review_id, body.reviewer)
    except ReviewError as error:
        raise _http_error(error) from error
    return ResolvedResponse(review_id=review_id, resolution="dismissed", call_id=None)
